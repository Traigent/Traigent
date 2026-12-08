"""Tests for loading TVL specifications."""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import pytest

from traigent.optimizers.random import RandomSearchOptimizer
from traigent.tvl.models import DomainSpec
from traigent.tvl.spec_loader import (
    _parse_exploration_parallelism,
    _resolve_algorithm,
    compile_constraint_expression,
    load_tvl_spec,
)
from traigent.utils.discrete_domains import discrete_values_for_config_param
from traigent.utils.exceptions import TVLValidationError

FIXTURE_SPEC = Path("tests/fixtures/tvl/rag_campus_orientation.yml")


class TestLoadTvlSpecErrors:
    """Tests for error handling in load_tvl_spec."""

    def test_file_not_found_raises_error(self, tmp_path: Path) -> None:
        """Missing spec file raises TVLValidationError."""
        nonexistent = tmp_path / "does_not_exist.tvl.yml"
        with pytest.raises(TVLValidationError, match="not found"):
            load_tvl_spec(spec_path=nonexistent)

    def test_non_mapping_spec_raises_error(self, tmp_path: Path) -> None:
        """Spec that is not a mapping raises TVLValidationError."""
        spec_file = tmp_path / "invalid.tvl.yml"
        spec_file.write_text("- item1\n- item2\n")  # List instead of mapping

        with pytest.raises(TVLValidationError, match="must be a mapping"):
            load_tvl_spec(spec_path=spec_file)

    def test_tvl_version_numeric_converted_to_string(self, tmp_path: Path) -> None:
        """Numeric tvl_version is converted to string."""
        spec_content = """
tvl_version: 0.9

tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)
        # tvl_version should be string
        assert artifact.tvl_version == "0.9"

    def test_spec_without_tvars_or_configuration_space(self, tmp_path: Path) -> None:
        """Spec without tvars or configuration_space gets empty config space."""
        spec_content = """
objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)
        # Should have empty configuration space
        assert artifact.configuration_space == {}


def test_loads_configuration_space_and_objectives() -> None:
    """Ensure the sample spec normalizes spaces/objectives."""

    artifact = load_tvl_spec(spec_path=FIXTURE_SPEC)

    assert "model" in artifact.configuration_space
    assert artifact.configuration_space["temperature"] == (0.1, 0.8)
    assert artifact.objective_schema is not None
    assert [obj.name for obj in artifact.objective_schema.objectives] == [
        "answer_quality",
        "response_latency",
        "token_cost",
    ]
    # TVL 0.9 uses exploration_budgets instead of legacy budget
    assert artifact.exploration_budgets is not None
    assert artifact.exploration_budgets.max_trials == 60
    assert artifact.metadata["spec_id"] == "rag-campus-orientation"


def test_environment_overrides_budget_and_space() -> None:
    """Environment overlays update the merged spec before normalization."""

    artifact = load_tvl_spec(spec_path=FIXTURE_SPEC, environment="finals_week")

    # TVL 0.9 uses exploration_budgets instead of legacy budget
    assert artifact.exploration_budgets is not None
    assert artifact.exploration_budgets.max_trials == 90
    # Integer tvars produce int ranges, not float
    assert artifact.configuration_space["retrieval_depth"] == (3, 8)


def test_environment_overlay_out_of_domain_default_fails_closed(
    tmp_path: Path,
) -> None:
    """Invalid defaults introduced by the active environment fail closed."""
    spec_content = """
configuration_space:
  temperature:
    type: continuous
    range: [0.0, 1.0]
    default: 0.5

environments:
  production:
    overrides:
      configuration_space:
        temperature:
          default: 2.0

objectives:
  - name: accuracy
    direction: maximize
"""
    spec_file = tmp_path / "env-invalid-default.tvl.yml"
    spec_file.write_text(spec_content)

    with pytest.raises(TVLValidationError) as exc_info:
        load_tvl_spec(spec_path=spec_file, environment="production")

    message = str(exc_info.value)
    assert "TVL schema validation failed" in message
    assert "temperature" in message
    assert "outside declared domain" in message


def test_environment_overlay_valid_default_loads(tmp_path: Path) -> None:
    """Valid defaults introduced by the active environment still load."""
    spec_content = """
configuration_space:
  temperature:
    type: continuous
    range: [0.0, 1.0]
    default: 0.5

environments:
  production:
    overrides:
      configuration_space:
        temperature:
          default: 0.7

objectives:
  - name: accuracy
    direction: maximize
"""
    spec_file = tmp_path / "env-valid-default.tvl.yml"
    spec_file.write_text(spec_content)

    artifact = load_tvl_spec(spec_path=spec_file, environment="production")

    assert artifact.default_config == {"temperature": 0.7}
    assert artifact.configuration_space["temperature"] == (0.0, 1.0)


def test_base_out_of_domain_default_still_fails_before_overlay(
    tmp_path: Path,
) -> None:
    """Base-spec validation still fails before considering environment overlays."""
    spec_content = """
configuration_space:
  temperature:
    type: continuous
    range: [0.0, 1.0]
    default: 2.0

environments:
  production:
    overrides:
      configuration_space:
        temperature:
          default: 0.5

objectives:
  - name: accuracy
    direction: maximize
"""
    spec_file = tmp_path / "base-invalid-default.tvl.yml"
    spec_file.write_text(spec_content)

    with pytest.raises(TVLValidationError) as exc_info:
        load_tvl_spec(spec_path=spec_file, environment="production")

    message = str(exc_info.value)
    assert "TVL schema validation failed" in message
    assert "temperature" in message
    assert "outside declared domain" in message


def test_compiled_constraints_attach_metadata() -> None:
    """Constraints are converted to decorator callables with metadata."""

    artifact = load_tvl_spec(spec_path=FIXTURE_SPEC)
    assert artifact.constraints, "spec defines constraints"
    constraint = artifact.constraints[0]
    meta = getattr(constraint, "__tvl_constraint__", {})
    # TVL 0.9 structural constraints use id from the constraint definition
    assert meta["id"] == "campus-hour-latency"
    assert isinstance(constraint({"response_latency_ms": 800}, None), bool)


def test_structural_constraint_validation_rejects_unknown_params(
    tmp_path: Path,
) -> None:
    """validate_constraints=True should fail fast on unknown params.* references."""
    spec_content = """
tvl_version: "0.9"
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]
constraints:
  structural:
    - expr: "params.model == 'gpt-4o' and params.unknown_model == 'gpt-4o'"
objectives:
  - name: accuracy
    direction: maximize
"""
    spec_file = tmp_path / "unknown_params.tvl.yml"
    spec_file.write_text(spec_content)

    with pytest.raises(TVLValidationError, match="unknown_model"):
        load_tvl_spec(spec_path=spec_file, validate_constraints=True)


def test_structural_constraint_validation_can_be_disabled(tmp_path: Path) -> None:
    """validate_constraints=False should skip plugin-based structural validation."""
    spec_content = """
tvl_version: "0.9"
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]
constraints:
  structural:
    - expr: "params.model == 'gpt-4o' and params.unknown_model == 'gpt-4o'"
objectives:
  - name: accuracy
    direction: maximize
"""
    spec_file = tmp_path / "unknown_params_skip.tvl.yml"
    spec_file.write_text(spec_content)

    artifact = load_tvl_spec(spec_path=spec_file, validate_constraints=False)
    assert len(artifact.constraints) == 1


def test_constraint_expression_rejects_dunder_attribute_access() -> None:
    """Constraint evaluator rejects dunder attribute traversal."""
    with pytest.raises(TVLValidationError, match="Unsafe attribute access"):
        compile_constraint_expression("params.__class__", label="dunder_escape")


def test_constraint_expression_rejects_non_whitelisted_calls() -> None:
    """Only safe call targets are allowed in constraint expressions."""
    with pytest.raises(TVLValidationError, match="Unsupported function call"):
        compile_constraint_expression("params.get('temperature') == 0.2", label="calls")


def test_constraint_expression_allows_math_function_calls() -> None:
    """math.<fn> calls are preserved for legitimate numeric constraints."""
    evaluator = compile_constraint_expression(
        "math.sqrt(params.value) <= 4.0", label="math_ok"
    )
    assert evaluator({"value": 16.0}, None) is True


def test_legacy_formats_emit_deprecation_warnings(tmp_path) -> None:
    """Legacy TVL formats emit DeprecationWarnings during spec loading."""
    # Inline legacy fixture: doc examples are kept strict-valid, so the
    # deprecated constructs live here, owned by the test.
    legacy_spec = tmp_path / "legacy.tvl.yml"
    legacy_spec.write_text(
        """
configuration_space:
  model:
    type: categorical
    values: ["gpt-4o-mini", "gpt-4o"]
  temperature:
    type: continuous
    range: [0.0, 1.0]

constraints:
  - id: temperature-limit
    type: expression
    rule: 'params.temperature <= 0.8'
    error_message: "Keep temperature reasonable"

optimization:
  objectives:
    - name: accuracy
      direction: maximize
""",
        encoding="utf-8",
    )
    with pytest.warns(DeprecationWarning) as record:
        load_tvl_spec(spec_path=legacy_spec)

    messages = [str(w.message) for w in record]
    assert any("configuration_space" in message for message in messages)
    assert any("constraints" in message for message in messages)
    assert any("optimization" in message for message in messages)


class TestDerivedConstraintParsing:
    """Tests for TVL 0.9 derived constraint parsing."""

    def test_parses_derived_constraints(self) -> None:
        """Derived constraints are parsed and stored."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4", "gpt-3.5"]
  - name: max_tokens
    type: int
    domain:
      range: [256, 4096]

constraints:
  structural:
    - when: "params.model == 'gpt-4'"
      then: "params.max_tokens <= 2048"
  derived:
    - require: "env.budget >= 1000"
    - require: "env.price_per_token * max_tokens <= env.quota"
      description: "Token budget constraint"

objectives:
  - name: accuracy
    direction: maximize
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tvl.yml", delete=False
        ) as f:
            f.write(spec_content)
            f.flush()

            artifact = load_tvl_spec(spec_path=f.name)

            # Derived constraints should be parsed
            assert artifact.derived_constraints is not None
            assert len(artifact.derived_constraints) == 2
            assert artifact.derived_constraints[0].require == "env.budget >= 1000"
            assert (
                artifact.derived_constraints[1].require
                == "env.price_per_token * max_tokens <= env.quota"
            )
            assert (
                artifact.derived_constraints[1].description == "Token budget constraint"
            )

    def test_no_derived_constraints_returns_none(self) -> None:
        """When no derived constraints exist, returns None."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4", "gpt-3.5"]

constraints:
  structural:
    - expr: "params.model in ['gpt-4', 'gpt-3.5']"

objectives:
  - name: accuracy
    direction: maximize
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tvl.yml", delete=False
        ) as f:
            f.write(spec_content)
            f.flush()

            artifact = load_tvl_spec(spec_path=f.name)
            assert artifact.derived_constraints is None

    def test_invalid_derived_constraint_raises(self) -> None:
        """Invalid derived constraint raises TVLValidationError."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]

constraints:
  derived:
    - invalid_key: "something"

objectives:
  - name: accuracy
    direction: maximize
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tvl.yml", delete=False
        ) as f:
            f.write(spec_content)
            f.flush()

            with pytest.raises(TVLValidationError, match="requires a 'require' string"):
                load_tvl_spec(spec_path=f.name)

    def test_legacy_format_has_no_derived_constraints(self) -> None:
        """Legacy format (list constraints) returns None for derived_constraints."""
        # The fixture uses legacy format
        artifact = load_tvl_spec(spec_path=FIXTURE_SPEC)
        assert artifact.derived_constraints is None

    def test_derived_constraints_compiled_to_callables(self) -> None:
        """Derived constraints using params are compiled to runtime callables."""
        spec_content = """
tvars:
  - name: temperature
    type: float
    domain:
      range: [0.0, 2.0]
  - name: top_p
    type: float
    domain:
      range: [0.0, 1.0]

constraints:
  derived:
    - require: "params.temperature + params.top_p <= 1.5"
      description: "Combined temperature and top_p should not exceed 1.5"

objectives:
  - name: accuracy
    direction: maximize
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tvl.yml", delete=False
        ) as f:
            f.write(spec_content)
            f.flush()

            artifact = load_tvl_spec(spec_path=f.name)

            # Derived constraints should be parsed AND compiled as callables
            assert artifact.derived_constraints is not None
            assert len(artifact.derived_constraints) == 1

            # The derived constraint should also be in the constraints list
            # (structural constraints count + derived constraints count)
            assert len(artifact.constraints) == 1  # 1 derived constraint compiled

            # Test that the constraint callable works correctly
            constraint_callable = artifact.constraints[0]

            # Should pass: 0.5 + 0.5 = 1.0 <= 1.5
            assert constraint_callable({"temperature": 0.5, "top_p": 0.5}, None) is True

            # Should fail: 1.0 + 0.8 = 1.8 > 1.5
            assert (
                constraint_callable({"temperature": 1.0, "top_p": 0.8}, None) is False
            )

    def test_derived_constraints_combined_with_structural(self) -> None:
        """Both structural and derived constraints are included in constraints list."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4", "gpt-3.5"]
  - name: max_tokens
    type: int
    domain:
      range: [256, 4096]

constraints:
  structural:
    - when: "params.model == 'gpt-4'"
      then: "params.max_tokens <= 2048"
  derived:
    - require: "params.max_tokens >= 512"

objectives:
  - name: accuracy
    direction: maximize
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tvl.yml", delete=False
        ) as f:
            f.write(spec_content)
            f.flush()

            artifact = load_tvl_spec(spec_path=f.name)

            # Should have both structural and derived constraints compiled
            assert len(artifact.constraints) == 2  # 1 structural + 1 derived

            # Test derived constraint callable (the second one)
            derived_constraint = artifact.constraints[1]

            # Should pass: 1024 >= 512
            assert derived_constraint({"max_tokens": 1024}, None) is True

            # Should fail: 256 < 512
            assert derived_constraint({"max_tokens": 256}, None) is False


class TestTVL09FormatParsing:
    """Tests for TVL 0.9 format with tvars."""

    def test_tvars_parsed_correctly(self) -> None:
        """TVL 0.9 tvars format is parsed into TVarDecl objects."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4", "gpt-3.5", "claude-3"]
    default: "gpt-4"
  - name: temperature
    type: float
    domain:
      range: [0.0, 2.0]
      resolution: 0.1
    unit: "unitless"
  - name: use_cot
    type: bool
    default: true

objectives:
  - name: accuracy
    direction: maximize
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tvl.yml", delete=False
        ) as f:
            f.write(spec_content)
            f.flush()

            artifact = load_tvl_spec(spec_path=f.name)

            # TVars should be parsed
            assert artifact.tvars is not None
            assert len(artifact.tvars) == 3

            # Check model TVAR
            model_tvar = artifact.tvars[0]
            assert model_tvar.name == "model"
            assert model_tvar.type == "enum"
            assert model_tvar.raw_type == "enum[str]"
            assert model_tvar.default == "gpt-4"

            # Check temperature TVAR
            temp_tvar = artifact.tvars[1]
            assert temp_tvar.name == "temperature"
            assert temp_tvar.type == "float"
            assert temp_tvar.domain.kind == "range"
            assert temp_tvar.domain.range == (0.0, 2.0)
            assert temp_tvar.domain.resolution is not None
            assert abs(temp_tvar.domain.resolution - 0.1) < 1e-10
            assert temp_tvar.unit == "unitless"

            # Check bool TVAR
            cot_tvar = artifact.tvars[2]
            assert cot_tvar.name == "use_cot"
            assert cot_tvar.type == "bool"
            assert cot_tvar.default is True

            # Configuration space should also be populated
            assert artifact.configuration_space["model"] == [
                "gpt-4",
                "gpt-3.5",
                "claude-3",
            ]
            # Declared resolution 0.1 makes the range a grid (#1612).
            assert artifact.configuration_space["temperature"] == [
                round(i * 0.1, 12) for i in range(21)
            ]
            assert artifact.configuration_space["use_cot"] == [True, False]

    def test_tvars_and_configuration_space_conflict_raises(self) -> None:
        """Using both tvars and configuration_space is an error."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]

configuration_space:
  model:
    type: categorical
    values: ["gpt-4"]

objectives:
  - name: accuracy
    direction: maximize
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tvl.yml", delete=False
        ) as f:
            f.write(spec_content)
            f.flush()

            with pytest.raises(TVLValidationError, match="both 'tvars'"):
                load_tvl_spec(spec_path=f.name)

    def test_registry_domain_requires_resolver(self) -> None:
        """Registry domains fail fast unless a resolver is provided."""
        spec_content = """
tvars:
  - name: scorer
    type: callable[ScorerProto]
    domain:
      registry: scorers
      filter: "version >= 2"

objectives:
  - name: accuracy
    direction: maximize
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tvl.yml", delete=False
        ) as f:
            f.write(spec_content)
            f.flush()

            with pytest.raises(TVLValidationError, match="registry_resolver"):
                load_tvl_spec(spec_path=f.name)

    def test_registry_domain_resolves_with_resolver(self) -> None:
        """Registry domains are resolved into concrete configuration values."""
        spec_content = """
tvars:
  - name: scorer
    type: callable[ScorerProto]
    domain:
      registry: scorers
      filter: "version >= 2"

objectives:
  - name: accuracy
    direction: maximize
"""

        class DummyResolver:
            def __init__(self) -> None:
                self.calls: list[tuple[str, str | None, str | None]] = []

            def resolve(
                self,
                registry_id: str,
                filter_expr: str | None = None,
                version: str | None = None,
            ) -> list[str]:
                self.calls.append((registry_id, filter_expr, version))
                return ["scorer_v2", "scorer_v3"]

        resolver = DummyResolver()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".tvl.yml", delete=False
        ) as f:
            f.write(spec_content)
            f.flush()

            artifact = load_tvl_spec(spec_path=f.name, registry_resolver=resolver)

            assert artifact.tvars is not None
            assert len(artifact.tvars) == 1

            scorer_tvar = artifact.tvars[0]
            assert scorer_tvar.domain.kind == "registry"
            assert scorer_tvar.domain.registry == "scorers"
            assert scorer_tvar.domain.filter == "version >= 2"

            assert artifact.configuration_space["scorer"] == ["scorer_v2", "scorer_v3"]
            assert resolver.calls == [("scorers", "version >= 2", None)]


class TestBandedObjectiveParsing:
    """Tests for TVL 0.9 banded objective parsing."""

    def test_parses_banded_objective_with_interval(self, tmp_path):
        """Test parsing banded objective with [L, U] interval."""
        spec_path = tmp_path / "banded.yaml"
        spec_content = """tvl:
  module: test.banded
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-01T00:00:00Z"
evaluation_set:
  dataset: s3://test/data.parquet
tvars:
  - name: temperature
    type: float
    domain:
      range: [0.0, 1.0]
objectives:
  - name: response_length
    band:
      target: [100, 200]
      test: TOST
      alpha: 0.05
promotion_policy:
  dominance: epsilon_pareto
"""
        spec_path.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_path)
        assert artifact.objective_schema is not None
        obj = artifact.objective_schema.objectives[0]
        assert obj.name == "response_length"
        assert obj.orientation == "band"
        assert obj.band is not None
        assert obj.band.low == 100
        assert obj.band.high == 200


class TestTVL09EnvironmentParsing:
    """Tests for TVL 0.9 environment section parsing."""

    def test_parses_environment_snapshot(self, tmp_path):
        """Test parsing environment snapshot with components."""
        spec_path = tmp_path / "env.yaml"
        spec_content = """tvl:
  module: test.env
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-15T10:30:00Z"
  components:
    retriever: bm25-v3
evaluation_set:
  dataset: s3://test/data.parquet
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
promotion_policy:
  dominance: epsilon_pareto
"""
        spec_path.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_path)
        assert artifact.environment_snapshot is not None
        assert artifact.environment_snapshot.snapshot_id == "2025-01-15T10:30:00Z"
        assert artifact.environment_snapshot.components["retriever"] == "bm25-v3"


class TestTVL09ExplorationParsing:
    """Tests for TVL 0.9 exploration section parsing."""

    def test_parses_convergence_criteria(self, tmp_path):
        """Test parsing convergence criteria."""
        spec_path = tmp_path / "convergence.yaml"
        spec_content = """tvl:
  module: test.conv
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-01T00:00:00Z"
evaluation_set:
  dataset: s3://test/data.parquet
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
promotion_policy:
  dominance: epsilon_pareto
exploration:
  strategy:
    type: nsga2
  convergence:
    metric: hypervolume_improvement
    window: 20
    threshold: 0.001
  budgets:
    max_trials: 200
"""
        spec_path.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_path)
        assert artifact.convergence is not None
        assert artifact.convergence.metric == "hypervolume_improvement"
        assert artifact.convergence.window == 20
        assert artifact.exploration_budgets is not None
        assert artifact.exploration_budgets.max_trials == 200


class TestExplorationBudgetsWiring:
    """Tests for TVL 0.9 exploration.budgets wiring to runtime_overrides."""

    def test_exploration_budgets_wired_to_runtime(self, tmp_path: Path) -> None:
        """TVL 0.9 exploration.budgets should be wired to runtime_overrides."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize

exploration:
  strategy:
    type: nsga2
  parallelism:
    max_parallel_trials: 4
  budgets:
    max_trials: 50
    max_spend_usd: 10.0
    max_wallclock_s: 1800
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)
        overrides = artifact.runtime_overrides()

        assert overrides.get("algorithm") == "nsga2"
        assert overrides.get("max_trials") == 50
        assert overrides.get("cost_limit") == 10.0
        assert overrides.get("timeout") == 1800
        parallel_config = overrides.get("parallel_config")
        assert parallel_config is not None
        assert parallel_config.trial_concurrency == 4
        assert "parallel_trials" not in overrides

    def test_exploration_and_optimization_conflict_raises(self, tmp_path: Path) -> None:
        """Error should be raised if both exploration and optimization exist."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize

optimization:
  budget:
    max_trials:
      value: 30

exploration:
  budgets:
    max_trials: 50
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        with pytest.raises(
            TVLValidationError, match="both 'exploration' and 'optimization'"
        ):
            load_tvl_spec(spec_path=spec_file)

    def test_strategy_dict_format_works(self, tmp_path: Path) -> None:
        """Strategy as dict {type: ...} should be parsed correctly."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize

exploration:
  strategy:
    type: bayesian
    initial_sampling: sobol
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)
        overrides = artifact.runtime_overrides()

        assert overrides.get("algorithm") == "bayesian"

    def test_legacy_budget_takes_precedence_over_exploration(
        self, tmp_path: Path
    ) -> None:
        """Legacy optimization.budget should take precedence over exploration.budgets."""
        # This test uses only optimization (legacy) to verify it works
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize

optimization:
  strategy: nsga2
  budget:
    max_trials:
      value: 100
    timeout_seconds: 3600
    parallel_trials: 8
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            artifact = load_tvl_spec(spec_path=spec_file)

        overrides = artifact.runtime_overrides()

        # Legacy budget values should be used
        assert overrides.get("max_trials") == 100
        assert overrides.get("timeout") == 3600
        parallel_config = overrides.get("parallel_config")
        assert parallel_config is not None
        assert parallel_config.trial_concurrency == 8
        assert "parallel_trials" not in overrides

    def test_exploration_budgets_only_when_no_legacy(self, tmp_path: Path) -> None:
        """exploration.budgets fields are used when legacy budget is not set."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize

exploration:
  budgets:
    max_trials: 75
    max_spend_usd: 25.0
    max_wallclock_s: 2400
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)
        overrides = artifact.runtime_overrides()

        assert overrides.get("max_trials") == 75
        assert overrides.get("cost_limit") == 25.0
        assert overrides.get("timeout") == 2400

    def test_exploration_parallelism_only(self, tmp_path: Path) -> None:
        """exploration.parallelism alone adds parallel_config."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize

exploration:
  parallelism:
    max_parallel_trials: 6
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)
        overrides = artifact.runtime_overrides()

        parallel_config = overrides.get("parallel_config")
        assert parallel_config is not None
        assert parallel_config.trial_concurrency == 6
        assert "parallel_trials" not in overrides
        # Should not have other budget keys
        assert "max_trials" not in overrides
        assert "timeout" not in overrides

    def test_empty_exploration_returns_minimal_overrides(self, tmp_path: Path) -> None:
        """Empty exploration section returns minimal overrides."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize

exploration: {}
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)
        overrides = artifact.runtime_overrides()

        # Should not have budget keys when exploration is empty
        assert "max_trials" not in overrides
        assert "timeout" not in overrides
        assert "parallel_trials" not in overrides
        assert "parallel_config" not in overrides
        assert "cost_limit" not in overrides

    def test_legacy_budget_max_total_examples(self, tmp_path: Path) -> None:
        """Legacy budget.max_total_examples is wired to runtime_overrides."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize

optimization:
  budget:
    max_trials:
      value: 50
    max_total_examples: 1000
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            artifact = load_tvl_spec(spec_path=spec_file)

        overrides = artifact.runtime_overrides()

        assert overrides.get("max_total_examples") == 1000

    def test_legacy_budget_samples_include_pruned(self, tmp_path: Path) -> None:
        """Legacy budget.samples_include_pruned is wired to runtime_overrides."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize

optimization:
  budget:
    max_trials:
      value: 50
    samples_include_pruned: true
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            artifact = load_tvl_spec(spec_path=spec_file)

        overrides = artifact.runtime_overrides()

        assert overrides.get("samples_include_pruned") is True


class TestParseExplorationParallelism:
    """Unit tests for _parse_exploration_parallelism() function."""

    def test_returns_none_for_none_input(self) -> None:
        """None input returns None."""
        assert _parse_exploration_parallelism(None) is None

    def test_returns_none_for_string_input(self) -> None:
        """String input (non-dict) returns None."""
        assert _parse_exploration_parallelism("invalid") is None

    def test_returns_none_for_list_input(self) -> None:
        """List input (non-dict) returns None."""
        assert _parse_exploration_parallelism([1, 2, 3]) is None

    def test_returns_none_for_int_input(self) -> None:
        """Integer input (non-dict) returns None."""
        assert _parse_exploration_parallelism(42) is None

    def test_returns_none_when_parallelism_key_missing(self) -> None:
        """Empty dict (no parallelism key) returns None."""
        assert _parse_exploration_parallelism({}) is None

    def test_returns_none_when_parallelism_is_string(self) -> None:
        """parallelism as string (not dict) returns None."""
        assert _parse_exploration_parallelism({"parallelism": "not_dict"}) is None

    def test_returns_none_when_parallelism_is_list(self) -> None:
        """parallelism as list (not dict) returns None."""
        assert _parse_exploration_parallelism({"parallelism": []}) is None

    def test_returns_none_when_max_parallel_trials_missing(self) -> None:
        """parallelism dict without max_parallel_trials returns None."""
        assert _parse_exploration_parallelism({"parallelism": {}}) is None

    def test_returns_none_when_max_parallel_trials_is_string(self) -> None:
        """max_parallel_trials as string (not int) returns None."""
        result = _parse_exploration_parallelism(
            {"parallelism": {"max_parallel_trials": "4"}}
        )
        assert result is None

    def test_returns_none_when_max_parallel_trials_is_float(self) -> None:
        """max_parallel_trials as float (not int) returns None."""
        result = _parse_exploration_parallelism(
            {"parallelism": {"max_parallel_trials": 4.5}}
        )
        assert result is None

    def test_extracts_max_parallel_trials_correctly(self) -> None:
        """Valid max_parallel_trials integer is extracted."""
        result = _parse_exploration_parallelism(
            {"parallelism": {"max_parallel_trials": 4}}
        )
        assert result == 4

    def test_handles_zero_parallel_trials(self) -> None:
        """Zero is a valid integer value."""
        result = _parse_exploration_parallelism(
            {"parallelism": {"max_parallel_trials": 0}}
        )
        assert result == 0

    def test_handles_large_parallel_trials(self) -> None:
        """Large integer values are handled."""
        result = _parse_exploration_parallelism(
            {"parallelism": {"max_parallel_trials": 999999}}
        )
        assert result == 999999

    def test_boolean_passes_int_check(self) -> None:
        """Python quirk: isinstance(True, int) == True.

        This documents current behavior. In Python, bool is a subclass of int,
        so True/False pass isinstance(x, int) checks.
        """
        result = _parse_exploration_parallelism(
            {"parallelism": {"max_parallel_trials": True}}
        )
        # Current behavior: True passes the int check
        assert result is True


class TestTVLHeaderParsing:
    """Tests for TVL 0.9 header (tvl section) parsing."""

    def test_parses_module_namespace(self, tmp_path: Path) -> None:
        """Test that tvl.module is correctly parsed."""
        spec_content = """
tvl:
  module: corp.product.spec
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-01T00:00:00Z"
evaluation_set:
  dataset: s3://test/data.parquet
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
promotion_policy:
  dominance: epsilon_pareto
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        assert artifact.tvl_header is not None
        assert artifact.tvl_header.module == "corp.product.spec"

    def test_parses_validation_flags(self, tmp_path: Path) -> None:
        """Test that validation flags are correctly parsed."""
        spec_content = """
tvl:
  module: test.spec
  validation:
    skip_budget_checks: true
    skip_cost_estimation: true
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-01T00:00:00Z"
evaluation_set:
  dataset: s3://test/data.parquet
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
promotion_policy:
  dominance: epsilon_pareto
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        assert artifact.tvl_header is not None
        assert artifact.tvl_header.skip_budget_checks is True
        assert artifact.tvl_header.skip_cost_estimation is True

    def test_missing_module_raises_error(self, tmp_path: Path) -> None:
        """Test that missing tvl.module raises TVLValidationError."""
        spec_content = """
tvl:
  validation:
    skip_budget_checks: true
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        with pytest.raises(TVLValidationError, match="'module' string"):
            load_tvl_spec(spec_path=spec_file)

    def test_no_tvl_header_returns_none(self, tmp_path: Path) -> None:
        """Test that missing tvl section returns None for tvl_header."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        assert artifact.tvl_header is None


class TestEvaluationSetParsing:
    """Tests for TVL 0.9 evaluation_set section parsing."""

    def test_parses_dataset_and_seed(self, tmp_path: Path) -> None:
        """Test parsing evaluation_set with dataset and seed."""
        spec_content = """
tvl:
  module: test.eval
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-01T00:00:00Z"
evaluation_set:
  dataset: s3://datasets/eval.jsonl
  seed: 42
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
promotion_policy:
  dominance: epsilon_pareto
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        assert artifact.evaluation_set is not None
        assert artifact.evaluation_set.dataset == "s3://datasets/eval.jsonl"
        assert artifact.evaluation_set.seed == 42

    def test_seed_optional(self, tmp_path: Path) -> None:
        """Test that evaluation_set.seed is optional."""
        spec_content = """
tvl:
  module: test.eval
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-01T00:00:00Z"
evaluation_set:
  dataset: s3://datasets/eval.jsonl
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
promotion_policy:
  dominance: epsilon_pareto
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        assert artifact.evaluation_set is not None
        assert artifact.evaluation_set.dataset == "s3://datasets/eval.jsonl"
        assert artifact.evaluation_set.seed is None

    def test_missing_dataset_raises_error(self, tmp_path: Path) -> None:
        """Test that missing evaluation_set.dataset raises error."""
        spec_content = """
tvl:
  module: test.eval
evaluation_set:
  seed: 42
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        with pytest.raises(TVLValidationError, match="'dataset' string"):
            load_tvl_spec(spec_path=spec_file)

    def test_no_evaluation_set_returns_none(self, tmp_path: Path) -> None:
        """Test that missing evaluation_set returns None."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        assert artifact.evaluation_set is None


class TestBandedObjectiveCenterTol:
    """Tests for banded objectives with center/tolerance format."""

    def test_parses_banded_objective_with_center_tol(self, tmp_path: Path) -> None:
        """Test parsing banded objective with {center, tol} format."""
        spec_content = """
tvl:
  module: test.banded
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-01T00:00:00Z"
evaluation_set:
  dataset: s3://test/data.parquet
tvars:
  - name: temperature
    type: float
    domain:
      range: [0.0, 1.0]
objectives:
  - name: cost_per_query
    band:
      target:
        center: 0.01
        tol: 0.005
      test: TOST
      alpha: 0.05
promotion_policy:
  dominance: epsilon_pareto
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        assert artifact.objective_schema is not None
        obj = artifact.objective_schema.objectives[0]
        assert obj.name == "cost_per_query"
        assert obj.orientation == "band"
        assert obj.band is not None
        # center=0.01, tol=0.005 -> low=0.005, high=0.015
        assert obj.band.low == pytest.approx(0.005)
        assert obj.band.high == pytest.approx(0.015)
        assert obj.band_alpha == 0.05

    def test_mixed_standard_and_banded_objectives(self, tmp_path: Path) -> None:
        """Test parsing spec with both standard and banded objectives."""
        spec_content = """
tvl:
  module: test.mixed
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-01T00:00:00Z"
evaluation_set:
  dataset: s3://test/data.parquet
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4", "gpt-3.5"]
objectives:
  - name: quality
    direction: maximize
  - name: latency
    direction: minimize
  - name: response_length
    band:
      target: [100, 200]
      test: TOST
      alpha: 0.05
promotion_policy:
  dominance: epsilon_pareto
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        assert artifact.objective_schema is not None
        objectives = artifact.objective_schema.objectives
        assert len(objectives) == 3

        # Standard objectives
        assert objectives[0].name == "quality"
        assert objectives[0].orientation == "maximize"
        assert objectives[0].band is None

        assert objectives[1].name == "latency"
        assert objectives[1].orientation == "minimize"
        assert objectives[1].band is None

        # Banded objective
        assert objectives[2].name == "response_length"
        assert objectives[2].orientation == "band"
        assert objectives[2].band is not None
        assert objectives[2].band.low == 100
        assert objectives[2].band.high == 200


class TestConvergenceCriteriaWiring:
    """Tests for TVL 0.9 convergence criteria in runtime overrides."""

    def test_convergence_included_in_runtime_overrides(self, tmp_path: Path) -> None:
        """Test that convergence criteria are included in runtime_overrides."""
        spec_content = """
tvl:
  module: test.convergence
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-01T00:00:00Z"
evaluation_set:
  dataset: s3://test/data.parquet
exploration:
  convergence:
    metric: hypervolume_improvement
    window: 15
    threshold: 0.005
tvars:
  - name: temperature
    type: float
    domain:
      range: [0.0, 1.0]
objectives:
  - name: quality
    direction: maximize
  - name: latency
    direction: minimize
promotion_policy:
  dominance: epsilon_pareto
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        overrides = artifact.runtime_overrides()

        assert overrides["convergence_metric"] == "hypervolume_improvement"
        assert overrides["convergence_window"] == 15
        assert overrides["convergence_threshold"] == 0.005

    def test_no_convergence_when_not_specified(self, tmp_path: Path) -> None:
        """Test that convergence keys are absent when not specified."""
        spec_content = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4"]
objectives:
  - name: quality
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        overrides = artifact.runtime_overrides()

        assert "convergence_metric" not in overrides
        assert "convergence_window" not in overrides
        assert "convergence_threshold" not in overrides

    def test_convergence_default_values(self, tmp_path: Path) -> None:
        """Test that convergence defaults are applied when partially specified."""
        spec_content = """
tvl:
  module: test.defaults
tvl_version: "0.9"
environment:
  snapshot_id: "2025-01-01T00:00:00Z"
evaluation_set:
  dataset: s3://test/data.parquet
exploration:
  convergence:
    window: 10
tvars:
  - name: temperature
    type: float
    domain:
      range: [0.0, 1.0]
objectives:
  - name: quality
    direction: maximize
promotion_policy:
  dominance: epsilon_pareto
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)
        artifact = load_tvl_spec(spec_path=spec_file)

        # Defaults are: metric=hypervolume_improvement, threshold=0.01
        overrides = artifact.runtime_overrides()
        assert overrides["convergence_metric"] == "hypervolume_improvement"
        assert overrides["convergence_window"] == 10
        assert overrides["convergence_threshold"] == 0.01  # default


class TestResolveAlgorithm:
    """Unit tests for _resolve_algorithm() function."""

    def test_returns_none_for_none_section(self) -> None:
        """None section returns None."""
        assert _resolve_algorithm(None) is None

    def test_returns_none_for_string_section(self) -> None:
        """String section (non-dict) returns None."""
        assert _resolve_algorithm("invalid") is None

    def test_returns_none_for_list_section(self) -> None:
        """List section (non-dict) returns None."""
        assert _resolve_algorithm([1, 2, 3]) is None

    def test_returns_none_when_strategy_missing(self) -> None:
        """Empty dict (no strategy key) returns None."""
        assert _resolve_algorithm({}) is None

    def test_returns_none_when_strategy_is_none(self) -> None:
        """strategy: None returns None."""
        assert _resolve_algorithm({"strategy": None}) is None

    def test_returns_none_when_strategy_is_int(self) -> None:
        """strategy as int (not str or dict) returns None."""
        assert _resolve_algorithm({"strategy": 123}) is None

    def test_dict_strategy_extracts_type(self) -> None:
        """Dict strategy with type key extracts the type."""
        result = _resolve_algorithm({"strategy": {"type": "bayesian"}})
        assert result == "bayesian"

    def test_dict_strategy_without_type_returns_none(self) -> None:
        """Dict strategy without type key returns None."""
        assert _resolve_algorithm({"strategy": {"no_type": "x"}}) is None

    def test_empty_dict_strategy_returns_none(self) -> None:
        """Empty dict strategy returns None."""
        assert _resolve_algorithm({"strategy": {}}) is None

    def test_string_strategy_normalizes_case(self) -> None:
        """String strategy is case-insensitive."""
        assert _resolve_algorithm({"strategy": "PARETO_OPTIMAL"}) == "nsga2"
        assert _resolve_algorithm({"strategy": "Pareto_Optimal"}) == "nsga2"

    def test_unknown_strategy_returned_lowercase(self) -> None:
        """Unknown strategy values are returned as-is (lowercased)."""
        assert _resolve_algorithm({"strategy": "Custom_Algo"}) == "custom_algo"

    def test_mapping_pareto_optimal(self) -> None:
        """pareto_optimal maps to nsga2."""
        assert _resolve_algorithm({"strategy": "pareto_optimal"}) == "nsga2"

    def test_mapping_nsga2(self) -> None:
        """nsga2 maps to nsga2."""
        assert _resolve_algorithm({"strategy": "nsga2"}) == "nsga2"

    def test_mapping_grid(self) -> None:
        """grid maps to grid."""
        assert _resolve_algorithm({"strategy": "grid"}) == "grid"

    def test_mapping_grid_search(self) -> None:
        """grid_search maps to grid."""
        assert _resolve_algorithm({"strategy": "grid_search"}) == "grid"

    def test_mapping_random(self) -> None:
        """random maps to random."""
        assert _resolve_algorithm({"strategy": "random"}) == "random"

    def test_mapping_random_search(self) -> None:
        """random_search maps to random."""
        assert _resolve_algorithm({"strategy": "random_search"}) == "random"

    def test_mapping_bayesian(self) -> None:
        """bayesian maps to bayesian."""
        assert _resolve_algorithm({"strategy": "bayesian"}) == "bayesian"

    def test_mapping_tpe(self) -> None:
        """tpe maps to optuna."""
        assert _resolve_algorithm({"strategy": "tpe"}) == "optuna"

    def test_dict_strategy_with_extra_fields(self) -> None:
        """Dict strategy with extra fields still extracts type."""
        result = _resolve_algorithm(
            {
                "strategy": {
                    "type": "bayesian",
                    "initial_sampling": "sobol",
                    "n_warmup": 10,
                }
            }
        )
        assert result == "bayesian"


REMOVED_PRESET_NAMES = (
    "max_accuracy_then_cheapest_within_epsilon",
    "quality_floor_min_cost",
    "pareto_frontier",
)


def _spec_with_strategy(tmp_path: Path, strategy: str) -> Path:
    """A minimal, otherwise-valid legacy spec whose only oddity is ``strategy``."""
    spec_file = tmp_path / "test.tvl.yml"
    spec_file.write_text(f"""
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o", "gpt-4o-mini"]

objectives:
  - name: accuracy
    direction: maximize

optimization:
  strategy: {strategy}
""")
    return spec_file


class TestRetiredStrategyPresetInSpec:
    """A retired preset name in a spec is refused by name, at load time.

    ``optimization.strategy`` / ``exploration.strategy`` used to be read
    straight into ``algorithm``, so a spec naming one of the three removed
    presets loaded cleanly and only failed later, during the run, as
    ``OptimizationError: Unknown optimizer '<preset>'`` — after session
    creation. This is the route where a retired name is most likely to be
    *checked into a repo* rather than typed at a call site, so it is the one
    that most needs the by-name refusal the call sites already get.
    """

    @pytest.mark.parametrize("preset_name", REMOVED_PRESET_NAMES)
    def test_resolve_algorithm_refuses_a_retired_preset_by_name(
        self, preset_name: str
    ) -> None:
        """The name is never returned as an algorithm to fail on later."""
        with pytest.raises(TypeError) as excinfo:
            _resolve_algorithm({"strategy": preset_name})

        message = str(excinfo.value)
        lowered = message.lower()
        assert preset_name in message, message
        assert "named strategy preset" in lowered, message
        assert "removed" in lowered, message
        assert "algorithm=" in lowered, message
        assert "objectives=" in lowered, message
        # It must not send the reader back to the name that just failed.
        assert f"algorithm={preset_name}" not in message

    def test_dict_form_strategy_is_refused_too(self) -> None:
        """TVL 0.9's ``strategy: {type: ...}`` form goes through the same check."""
        with pytest.raises(TypeError, match="named strategy preset"):
            _resolve_algorithm({"strategy": {"type": "pareto_frontier"}})

    def test_a_nearby_legal_strategy_still_resolves(self) -> None:
        """The refusal is by exact name, not by resemblance."""
        assert _resolve_algorithm({"strategy": "pareto_optimal"}) == "nsga2"
        assert _resolve_algorithm({"strategy": "quality_floor"}) == "quality_floor"

    @pytest.mark.parametrize(
        "written",
        [
            "PARETO_FRONTIER",
            "Pareto_Frontier",
            "Quality_Floor_Min_Cost",
            "MAX_ACCURACY_THEN_CHEAPEST_WITHIN_EPSILON",
        ],
    )
    def test_a_case_variant_of_a_retired_preset_is_refused_too(
        self, written: str
    ) -> None:
        """Casing does not buy a retired name a way past this route.

        Unlike a call site, this function lowercases every strategy it
        resolves, so a case variant cannot reach a differently-cased
        ``register_optimizer`` name — it can only reach the retired preset.
        Refusing the literal spelling alone let ``PARETO_FRONTIER`` resolve to
        ``"pareto_frontier"`` and die mid-run as ``Unknown optimizer``, after
        the session existed: the failure the refusal exists to prevent.
        """
        with pytest.raises(TypeError) as excinfo:
            _resolve_algorithm({"strategy": written})

        message = str(excinfo.value)
        # The message names the spelling the spec actually used, so a reader
        # can find it in their file.
        assert written in message, message
        assert "named strategy preset" in message.lower(), message

    def test_a_case_variant_fails_at_load_time_not_mid_run(
        self, tmp_path: Path
    ) -> None:
        """End to end: the whole-file route refuses the cased spelling too."""
        spec_file = _spec_with_strategy(tmp_path, "PARETO_FRONTIER")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with pytest.raises(TypeError) as excinfo:
                load_tvl_spec(spec_path=spec_file)

        assert "PARETO_FRONTIER" in str(excinfo.value)
        assert "named strategy preset" in str(excinfo.value).lower()

    @pytest.mark.parametrize("preset_name", REMOVED_PRESET_NAMES)
    def test_loading_a_spec_naming_a_retired_preset_fails_at_load_time(
        self, tmp_path: Path, preset_name: str
    ) -> None:
        """End to end: ``load_tvl_spec`` raises rather than returning an artifact.

        Pinning the whole-file route, not just the helper: this is what runs
        before a session exists, and an artifact coming back at all is the
        regression — the run would then die much later on the resolved
        "algorithm".
        """
        spec_file = _spec_with_strategy(tmp_path, preset_name)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with pytest.raises(TypeError) as excinfo:
                load_tvl_spec(spec_path=spec_file)

        assert preset_name in str(excinfo.value)
        assert "named strategy preset" in str(excinfo.value).lower()


# T-5: Early Schema Validation Tests


class TestSchemaValidation:
    """Tests for T-5: Early schema validation at parse time."""

    def test_validate_tvl_schema_valid_spec(self) -> None:
        """Valid spec returns empty issues list."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "tvl_version": "0.9",
            "tvars": {
                "temperature": {"domain": {"type": "range", "low": 0.0, "high": 1.0}}
            },
            "objectives": [{"name": "accuracy", "direction": "maximize"}],
        }

        issues = validate_tvl_schema(data)
        assert issues == []

    def test_validate_unknown_top_level_sections(self) -> None:
        """Unknown top-level sections are flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "tvl_version": "0.9",
            "tvars": {"temperature": {"domain": [0.0, 1.0]}},
            "unknown_section": "should warn",
            "also_unknown": {"nested": "data"},
        }

        issues = validate_tvl_schema(data)
        assert len(issues) == 1
        assert "Unknown top-level sections" in issues[0]
        assert "also_unknown" in issues[0]
        assert "unknown_section" in issues[0]

    def test_validate_wrong_section_type(self) -> None:
        """Wrong type for known section is flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "tvars": "should be list or dict",  # Wrong type (string)
        }

        issues = validate_tvl_schema(data)
        # Should flag that tvars is wrong type (string instead of list/dict)
        assert any("tvars" in issue and "should be" in issue for issue in issues)

    def test_validate_tvar_missing_domain(self) -> None:
        """TVAR without domain field is flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "tvars": {
                "temperature": {"description": "missing domain"},
            }
        }

        issues = validate_tvl_schema(data)
        assert any("temperature" in issue and "domain" in issue for issue in issues)

    def test_validate_invalid_domain_type(self) -> None:
        """Invalid domain type is flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "tvars": {
                "model": {"domain": {"type": "invalid_type", "values": ["a", "b"]}}
            }
        }

        issues = validate_tvl_schema(data)
        assert any("invalid_type" in issue for issue in issues)

    def test_validate_domain_membership_and_numeric_ranges(self) -> None:
        """Out-of-domain defaults and invalid ranges are flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "tvl_version": "0.9",
            "tvars": [
                {
                    "name": "model",
                    "type": "enum[str]",
                    "domain": ["gpt-4o"],
                    "default": "claude-3",
                },
                {
                    "name": "temperature",
                    "type": "float",
                    "domain": {"range": [1.0, 0.0]},
                    "default": 0.5,
                },
            ],
            "defaults": {"unknown_tvar": 1},
        }

        issues = validate_tvl_schema(data)
        assert any(
            "model" in issue and "default" in issue and "declared domain" in issue
            for issue in issues
        )
        assert any(
            "temperature" in issue and "range lower bound" in issue for issue in issues
        )
        assert any(
            "unknown_tvar" in issue and "unknown TVAR" in issue for issue in issues
        )

    def test_validate_invalid_objective_direction(self) -> None:
        """Invalid objective direction is flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "objectives": [{"name": "accuracy", "direction": "increase"}]  # Invalid
        }

        issues = validate_tvl_schema(data)
        assert any("direction" in issue and "increase" in issue for issue in issues)

    def test_validate_constraint_missing_require(self) -> None:
        """Structural constraint without require field is flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "constraints": [
                {"type": "structural", "description": "missing require field"}
            ]
        }

        issues = validate_tvl_schema(data)
        assert any("require" in issue for issue in issues)

    def test_validate_invalid_constraint_type(self) -> None:
        """Invalid constraint type is flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {"constraints": [{"type": "unknown_type", "require": "x > 0"}]}

        issues = validate_tvl_schema(data)
        assert any("unknown_type" in issue for issue in issues)

    def test_validate_strict_mode_raises(self) -> None:
        """Strict mode raises TVLValidationError."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "tvars": "wrong type",
            "unknown_field": "should error",
        }

        from traigent.utils.exceptions import TVLValidationError

        with pytest.raises(TVLValidationError, match="schema validation failed"):
            validate_tvl_schema(data, strict=True)

    def test_load_tvl_spec_with_validate_schema_true(self, tmp_path: Path) -> None:
        """load_tvl_spec fails closed on schema validation errors."""
        spec_content = """
tvl_version: "0.9"
tvars:
  - name: temperature
    type: float
    domain: [0.0, 1.0]
unknown_section: should_warn
objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        with pytest.raises(TVLValidationError, match="TVL schema validation failed"):
            load_tvl_spec(spec_path=spec_file, validate_schema=True)

    def test_load_tvl_spec_raises_for_schema_errors_and_out_of_domain_default(
        self, tmp_path: Path
    ) -> None:
        """Invalid structure plus out-of-domain values raise at the load gate."""
        spec_content = """
tvl_version: "0.9"
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]
    default: "claude-3"
  - name: temperature
    type: float
    domain:
      range: [1.0, 0.0]
    default: 0.5
unknown_section: should_fail_closed
objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "invalid.tvl.yml"
        spec_file.write_text(spec_content)

        with pytest.raises(TVLValidationError) as exc_info:
            load_tvl_spec(spec_path=spec_file)

        message = str(exc_info.value)
        assert "TVL schema validation failed" in message
        assert "Unknown top-level sections" in message
        assert "model" in message and "declared domain" in message
        assert "temperature" in message and "range lower bound" in message

    def test_load_tvl_spec_loads_valid_domain_defaults(self, tmp_path: Path) -> None:
        """Valid defaults inside declared domains still load cleanly."""
        spec_content = """
tvl_version: "0.9"
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o", "gpt-4o-mini"]
    default: "gpt-4o"
  - name: temperature
    type: float
    domain:
      range: [0.0, 1.0]
    default: 0.5
objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "valid.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)

        assert artifact.default_config == {"model": "gpt-4o", "temperature": 0.5}
        assert artifact.configuration_space["model"] == ["gpt-4o", "gpt-4o-mini"]
        assert artifact.configuration_space["temperature"] == (0.0, 1.0)

    def test_load_tvl_spec_allows_cosmetic_deprecation_warnings(
        self, tmp_path: Path
    ) -> None:
        """Cosmetic legacy warnings do not trip the fail-closed schema gate."""
        spec_content = """
configuration_space:
  model:
    type: categorical
    values: ["gpt-4o-mini", "gpt-4o"]
    default: "gpt-4o-mini"
  temperature:
    type: continuous
    range: [0.0, 1.0]
    default: 0.2

constraints:
  - id: temperature-limit
    type: expression
    rule: 'params.temperature <= 0.8'
    error_message: "Keep temperature reasonable"

optimization:
  objectives:
    - name: accuracy
      direction: maximize
"""
        spec_file = tmp_path / "legacy.tvl.yml"
        spec_file.write_text(spec_content)

        with pytest.warns(DeprecationWarning):
            artifact = load_tvl_spec(spec_path=spec_file)

        assert artifact.default_config == {
            "model": "gpt-4o-mini",
            "temperature": 0.2,
        }

    def test_load_tvl_spec_with_validate_schema_false(self, tmp_path: Path) -> None:
        """load_tvl_spec can skip schema validation."""
        spec_content = """
tvars:
  - name: temperature
    type: float
    domain: [0.0, 1.0]
objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        # validate_schema=False skips early schema validation but the spec
        # must still be fully parsed: tvars, the derived configuration
        # space, and the objective schema all reflect the file's contents.
        artifact = load_tvl_spec(spec_path=spec_file, validate_schema=False)

        assert artifact.configuration_space == {"temperature": [0.0, 1.0]}
        assert artifact.tvars is not None
        assert len(artifact.tvars) == 1
        assert artifact.tvars[0].name == "temperature"
        assert artifact.tvars[0].type == "float"
        assert artifact.objective_schema is not None
        objective_names = [o.name for o in artifact.objective_schema.objectives]
        assert objective_names == ["accuracy"]

    def test_validate_dict_objectives_invalid_direction(self) -> None:
        """Dict-style objectives with invalid direction are flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "objectives": {
                "accuracy": {"direction": "up"},  # Invalid
                "latency": {"direction": "minimize"},  # Valid
            }
        }

        issues = validate_tvl_schema(data)
        assert any("accuracy" in issue and "direction" in issue for issue in issues)
        # Valid one should not be flagged
        assert not any("latency" in issue for issue in issues)

    def test_validate_constraints_dict_structure(self) -> None:
        """Dict-style constraints with wrong inner types are flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {
            "constraints": {
                "structural": "should be list",  # Wrong type
                "derived": [{"require": "valid"}],
            }
        }

        issues = validate_tvl_schema(data)
        assert any("structural" in issue and "list" in issue for issue in issues)

    def test_validate_exploration_budget_wrong_type(self) -> None:
        """exploration.budget.max_trials with wrong type is flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {"exploration": {"budget": {"max_trials": "not_an_int"}}}

        issues = validate_tvl_schema(data)
        assert any("max_trials" in issue and "integer" in issue for issue in issues)

    def test_validate_convergence_threshold_wrong_type(self) -> None:
        """exploration.convergence.threshold with wrong type is flagged."""
        from traigent.tvl.spec_loader import validate_tvl_schema

        data = {"exploration": {"convergence": {"threshold": "not_numeric"}}}

        issues = validate_tvl_schema(data)
        assert any("threshold" in issue and "numeric" in issue for issue in issues)


class TestTVLMultiAgentSupport:
    """Tests for multi-agent parameter mapping in TVL specs."""

    def test_tvar_agent_field_parsed_and_stored(self, tmp_path: Path) -> None:
        """Agent field on tvar is parsed and stored in TVarDecl."""
        spec_content = """
tvl_version: "0.9"
tvars:
  - name: financial_model
    type: enum[str]
    domain: ["gpt-4o", "gpt-4o-mini"]
    agent: financial

  - name: financial_temperature
    type: float
    domain: [0.0, 1.0]
    agent: financial

  - name: legal_model
    type: enum[str]
    domain: ["claude-3-opus"]
    agent: legal

  - name: max_retries
    type: int
    domain: [1, 5]
    # No agent - global parameter

objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "multi_agent.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)

        # Verify tvars have agent field
        assert artifact.tvars is not None
        assert len(artifact.tvars) == 4

        financial_model = next(t for t in artifact.tvars if t.name == "financial_model")
        financial_temp = next(
            t for t in artifact.tvars if t.name == "financial_temperature"
        )
        legal_model = next(t for t in artifact.tvars if t.name == "legal_model")
        max_retries = next(t for t in artifact.tvars if t.name == "max_retries")

        assert financial_model.agent == "financial"
        assert financial_temp.agent == "financial"
        assert legal_model.agent == "legal"
        assert max_retries.agent is None

    def test_parameter_agents_extracted_from_tvars(self, tmp_path: Path) -> None:
        """parameter_agents dict is extracted from tvars with agent field."""
        spec_content = """
tvl_version: "0.9"
tvars:
  - name: model_a
    type: enum[str]
    domain: ["gpt-4o"]
    agent: agent_a

  - name: model_b
    type: enum[str]
    domain: ["claude-3"]
    agent: agent_b

  - name: global_param
    type: int
    domain: [1, 10]

objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)

        # Verify parameter_agents is extracted
        assert artifact.parameter_agents is not None
        assert artifact.parameter_agents == {
            "model_a": "agent_a",
            "model_b": "agent_b",
        }
        # global_param should not be in parameter_agents (no agent field)
        assert "global_param" not in artifact.parameter_agents

    def test_parameter_agents_none_when_no_agents(self, tmp_path: Path) -> None:
        """parameter_agents is None when no tvars have agent field."""
        spec_content = """
tvl_version: "0.9"
tvars:
  - name: temperature
    type: float
    domain: [0.0, 1.0]

  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)

        # No agents specified, so parameter_agents should be None
        assert artifact.parameter_agents is None

    def test_parameter_agents_in_runtime_overrides(self, tmp_path: Path) -> None:
        """parameter_agents flows through runtime_overrides for orchestrator."""
        spec_content = """
tvl_version: "0.9"
tvars:
  - name: financial_model
    type: enum[str]
    domain: ["gpt-4o"]
    agent: financial

  - name: legal_model
    type: enum[str]
    domain: ["claude-3"]
    agent: legal

objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)
        overrides = artifact.runtime_overrides()

        # tvl_parameter_agents should be in runtime_overrides
        assert "tvl_parameter_agents" in overrides
        assert overrides["tvl_parameter_agents"] == {
            "financial_model": "financial",
            "legal_model": "legal",
        }

    def test_invalid_agent_field_type_ignored(self, tmp_path: Path) -> None:
        """Non-string agent field is ignored (not stored)."""
        spec_content = """
tvl_version: "0.9"
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]
    agent: 123  # Invalid - should be string

objectives:
  - name: accuracy
    direction: maximize
"""
        spec_file = tmp_path / "test.tvl.yml"
        spec_file.write_text(spec_content)

        artifact = load_tvl_spec(spec_path=spec_file)

        # Invalid agent type should be ignored
        assert artifact.tvars is not None
        model_tvar = artifact.tvars[0]
        assert model_tvar.agent is None
        assert artifact.parameter_agents is None


class TestSpecLevelInheritance:
    """Tests for TVL spec-level inheritance via 'extends' keyword."""

    def test_basic_extends_inherits_tvars(self, tmp_path: Path) -> None:
        """Child spec inherits tvars from base spec."""
        # Create base spec
        base_content = """
tvl_version: "0.9"
tvars:
  - name: base_param
    type: float
    domain:
      range: [0.0, 1.0]

objectives:
  - name: accuracy
    direction: maximize
"""
        base_file = tmp_path / "base.tvl.yml"
        base_file.write_text(base_content)

        # Create child spec that extends base
        child_content = """
extends: ./base.tvl.yml

tvars:
  - name: child_param
    type: int
    domain:
      range: [1, 10]
"""
        child_file = tmp_path / "child.tvl.yml"
        child_file.write_text(child_content)

        artifact = load_tvl_spec(spec_path=child_file)

        # Should have both base and child tvars
        assert artifact.tvars is not None
        tvar_names = [t.name for t in artifact.tvars]
        assert "base_param" in tvar_names
        assert "child_param" in tvar_names

    def test_extends_inherits_objectives(self, tmp_path: Path) -> None:
        """Child spec inherits objectives from base spec."""
        base_content = """
tvl_version: "0.9"
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: base_objective
    direction: maximize
"""
        base_file = tmp_path / "base.tvl.yml"
        base_file.write_text(base_content)

        child_content = """
extends: ./base.tvl.yml

objectives:
  - name: child_objective
    direction: minimize
"""
        child_file = tmp_path / "child.tvl.yml"
        child_file.write_text(child_content)

        artifact = load_tvl_spec(spec_path=child_file)

        # Should have both base and child objectives
        assert artifact.objective_schema is not None
        obj_names = [o.name for o in artifact.objective_schema.objectives]
        assert "base_objective" in obj_names
        assert "child_objective" in obj_names

    def test_extends_inherits_constraints(self, tmp_path: Path) -> None:
        """Child spec inherits constraints from base spec."""
        base_content = """
tvl_version: "0.9"
tvars:
  - name: temperature
    type: float
    domain:
      range: [0.0, 1.0]

objectives:
  - name: accuracy
    direction: maximize

constraints:
  structural:
    - expr: 'params.temperature <= 0.5'
      id: base-constraint
"""
        base_file = tmp_path / "base.tvl.yml"
        base_file.write_text(base_content)

        child_content = """
extends: ./base.tvl.yml

constraints:
  structural:
    - expr: 'params.temperature >= 0.1'
      id: child-constraint
"""
        child_file = tmp_path / "child.tvl.yml"
        child_file.write_text(child_content)

        artifact = load_tvl_spec(spec_path=child_file)

        # Should have both constraints
        assert len(artifact.constraints) == 2
        constraint_ids = [
            getattr(c, "__tvl_constraint__", {}).get("id", "")
            for c in artifact.constraints
        ]
        assert "base-constraint" in constraint_ids
        assert "child-constraint" in constraint_ids

    def test_extends_child_overrides_scalar_fields(self, tmp_path: Path) -> None:
        """Child spec overrides scalar fields from base spec."""
        base_content = """
tvl_version: "0.9"
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

metadata:
  owner: "base-owner@example.com"
  description: "Base description"

objectives:
  - name: accuracy
    direction: maximize
"""
        base_file = tmp_path / "base.tvl.yml"
        base_file.write_text(base_content)

        child_content = """
extends: ./base.tvl.yml

metadata:
  owner: "child-owner@example.com"
"""
        child_file = tmp_path / "child.tvl.yml"
        child_file.write_text(child_content)

        artifact = load_tvl_spec(spec_path=child_file)

        # Child should override owner but inherit description via deep merge
        assert artifact.metadata["owner"] == "child-owner@example.com"

    def test_extends_relative_path_resolution(self, tmp_path: Path) -> None:
        """Extends path is resolved relative to child spec location."""
        # Create subdirectory
        subdir = tmp_path / "specs"
        subdir.mkdir()

        base_content = """
tvl_version: "0.9"
tvars:
  - name: base_var
    type: float
    domain:
      range: [0.0, 1.0]

objectives:
  - name: accuracy
    direction: maximize
"""
        base_file = tmp_path / "base.tvl.yml"
        base_file.write_text(base_content)

        child_content = """
extends: ../base.tvl.yml

tvars:
  - name: child_var
    type: int
    domain:
      range: [1, 10]
"""
        child_file = subdir / "child.tvl.yml"
        child_file.write_text(child_content)

        artifact = load_tvl_spec(spec_path=child_file)

        assert artifact.tvars is not None
        tvar_names = [t.name for t in artifact.tvars]
        assert "base_var" in tvar_names
        assert "child_var" in tvar_names

    def test_extends_circular_dependency_raises_error(self, tmp_path: Path) -> None:
        """Circular extends chain raises TVLValidationError."""
        # Create circular dependency: A -> B -> A
        spec_a_content = """
extends: ./spec_b.tvl.yml

tvars:
  - name: a_var
    type: int
    domain: [1, 2, 3]

objectives:
  - name: accuracy
    direction: maximize
"""
        spec_b_content = """
extends: ./spec_a.tvl.yml

tvars:
  - name: b_var
    type: int
    domain: [4, 5, 6]

objectives:
  - name: latency
    direction: minimize
"""
        spec_a_file = tmp_path / "spec_a.tvl.yml"
        spec_b_file = tmp_path / "spec_b.tvl.yml"
        spec_a_file.write_text(spec_a_content)
        spec_b_file.write_text(spec_b_content)

        with pytest.raises(TVLValidationError, match="[Cc]ircular"):
            load_tvl_spec(spec_path=spec_a_file)

    def test_extends_base_not_found_raises_error(self, tmp_path: Path) -> None:
        """Missing base spec raises TVLValidationError."""
        child_content = """
extends: ./nonexistent.tvl.yml

tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize
"""
        child_file = tmp_path / "child.tvl.yml"
        child_file.write_text(child_content)

        with pytest.raises(TVLValidationError, match="[Bb]ase spec not found"):
            load_tvl_spec(spec_path=child_file)

    def test_extends_invalid_type_raises_error(self, tmp_path: Path) -> None:
        """Non-string extends value raises TVLValidationError."""
        child_content = """
extends: 123  # Invalid - should be string

tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4o"]

objectives:
  - name: accuracy
    direction: maximize
"""
        child_file = tmp_path / "child.tvl.yml"
        child_file.write_text(child_content)

        with pytest.raises(TVLValidationError, match="string"):
            load_tvl_spec(spec_path=child_file)

    def test_extends_chain_multiple_levels(self, tmp_path: Path) -> None:
        """Supports multiple levels of inheritance: grandparent -> parent -> child."""
        # Grandparent spec
        grandparent_content = """
tvl_version: "0.9"
tvars:
  - name: grandparent_var
    type: float
    domain:
      range: [0.0, 1.0]

objectives:
  - name: base_accuracy
    direction: maximize
"""
        grandparent_file = tmp_path / "grandparent.tvl.yml"
        grandparent_file.write_text(grandparent_content)

        # Parent spec extends grandparent
        parent_content = """
extends: ./grandparent.tvl.yml

tvars:
  - name: parent_var
    type: int
    domain:
      range: [1, 10]

objectives:
  - name: parent_latency
    direction: minimize
"""
        parent_file = tmp_path / "parent.tvl.yml"
        parent_file.write_text(parent_content)

        # Child spec extends parent
        child_content = """
extends: ./parent.tvl.yml

tvars:
  - name: child_var
    type: bool
    domain: [true, false]

objectives:
  - name: child_cost
    direction: minimize
"""
        child_file = tmp_path / "child.tvl.yml"
        child_file.write_text(child_content)

        artifact = load_tvl_spec(spec_path=child_file)

        # Should have all three levels of tvars
        assert artifact.tvars is not None
        tvar_names = [t.name for t in artifact.tvars]
        assert "grandparent_var" in tvar_names
        assert "parent_var" in tvar_names
        assert "child_var" in tvar_names

        # Should have all three levels of objectives
        assert artifact.objective_schema is not None
        obj_names = [o.name for o in artifact.objective_schema.objectives]
        assert "base_accuracy" in obj_names
        assert "parent_latency" in obj_names
        assert "child_cost" in obj_names

    def test_extends_with_derived_constraints(self, tmp_path: Path) -> None:
        """Derived constraints from base and child are combined."""
        base_content = """
tvl_version: "0.9"
tvars:
  - name: temperature
    type: float
    domain:
      range: [0.0, 1.0]
  - name: max_tokens
    type: int
    domain:
      range: [100, 1000]

constraints:
  derived:
    - require: "params.temperature <= 0.5"
      description: "Base temperature limit"

objectives:
  - name: accuracy
    direction: maximize
"""
        base_file = tmp_path / "base.tvl.yml"
        base_file.write_text(base_content)

        child_content = """
extends: ./base.tvl.yml

constraints:
  derived:
    - require: "params.max_tokens >= 200"
      description: "Child token minimum"
"""
        child_file = tmp_path / "child.tvl.yml"
        child_file.write_text(child_content)

        artifact = load_tvl_spec(spec_path=child_file)

        # Both derived constraints should be present
        assert artifact.derived_constraints is not None
        assert len(artifact.derived_constraints) == 2
        descriptions = [dc.description for dc in artifact.derived_constraints]
        assert "Base temperature limit" in descriptions
        assert "Child token minimum" in descriptions


class TestDerivedEnvironmentContextWarning1618:
    """Derived constraints are per-trial only; warn on environment.context."""

    _TEMPLATE = """
tvars:
  - name: model
    type: enum[str]
    domain: ["gpt-4", "gpt-4o"]

constraints:
  derived:
{derived}

objectives:
  - name: accuracy
    direction: maximize
"""

    def _load(self, tmp_path: Path, derived: str) -> list[str]:
        spec = tmp_path / "spec.tvl.yml"
        spec.write_text(self._TEMPLATE.format(derived=derived), encoding="utf-8")
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            load_tvl_spec(spec_path=spec)
        return [
            str(w.message) for w in record if "environment.context" in str(w.message)
        ]

    def test_warns_once_naming_constraint_ids(self, tmp_path: Path) -> None:
        msgs = self._load(
            tmp_path,
            '    - require: "environment.context.quota >= 1000"\n'
            '    - require: "env.budget >= 1"\n'
            '    - require: "environment.context.limit >= 5"',
        )
        assert len(msgs) == 1
        assert "derived_constraint_0" in msgs[0]
        assert "derived_constraint_2" in msgs[0]
        assert "derived_constraint_1" not in msgs[0]
        assert "per trial only" in msgs[0]

    def test_no_warning_without_environment_context(self, tmp_path: Path) -> None:
        assert self._load(tmp_path, '    - require: "env.budget >= 1000"') == []

    def test_spaced_form_is_not_detected(self, tmp_path: Path) -> None:
        """Boundary: the literal-text check does not see ``environment . context``."""
        assert (
            self._load(tmp_path, '    - require: "environment . context.quota >= 1000"')
            == []
        )

    def test_bracket_form_is_not_detected(self, tmp_path: Path) -> None:
        """Boundary: the literal-text check does not see ``environment["context"]``."""
        assert (
            self._load(
                tmp_path, '    - require: "environment[\\"context\\"].quota >= 1000"'
            )
            == []
        )

    def test_quoted_string_containing_text_is_flagged(self, tmp_path: Path) -> None:
        """Boundary: the literal-text check can match inside a string literal."""
        msgs = self._load(
            tmp_path,
            "    - require: \"model == 'environment.context'\"",
        )
        assert len(msgs) == 1
        assert "derived_constraint_0" in msgs[0]

    def test_warning_contains_no_values(self, tmp_path: Path) -> None:
        msgs = self._load(
            tmp_path,
            '    - require: "environment.context.secret_marker >= 987654"',
        )
        assert len(msgs) == 1
        assert "987654" not in msgs[0]
        assert "secret_marker" not in msgs[0]


def test_leading_bang_constraint_compiles_3229():
    from traigent.tvl.spec_loader import compile_constraint_expression as c

    assert c("!params.b", label="x")({"b": False}, {}) is True
    assert c("!params.b", label="x")({"b": True}, {}) is False
    assert c("!params.i == 1", label="x")({"i": 2}, {}) is True
    assert c("params.i > 0 && !params.b", label="x")({"i": 1, "b": False}, {})


class TestDuplicateTvarsAndValuesRejected:
    """Duplicate TVAR names and repeated enum values fail loudly (#3240).

    A silent last-wins on a duplicate name drops a searched domain, and a repeated
    value costs a duplicate trial in grid search. tvl-validate rejects both.
    """

    _HEADER = """
tvars:
"""
    _OBJECTIVES = """
objectives:
  - name: accuracy
    direction: maximize
"""

    def _load(self, tmp_path: Path, tvars_block: str):
        spec_file = tmp_path / "dup.tvl.yml"
        spec_file.write_text(self._HEADER + tvars_block + self._OBJECTIVES)
        return load_tvl_spec(spec_path=spec_file)

    def test_duplicate_tvar_name_is_rejected(self, tmp_path: Path) -> None:
        tvars = """  - name: model
    type: enum
    domain: [model-a, model-b]
  - name: model
    type: enum
    domain: [model-c]
"""
        with pytest.raises(TVLValidationError) as exc_info:
            self._load(tmp_path, tvars)

        message = str(exc_info.value)
        assert "duplicate TVAR name 'model'" in message
        assert "tvars[1]" in message

    def test_distinct_tvar_names_still_load(self, tmp_path: Path) -> None:
        """Control: the same two domains under distinct names are accepted."""
        tvars = """  - name: model
    type: enum
    domain: [model-a, model-b]
  - name: prompt_style
    type: enum
    domain: [terse, verbose]
"""
        artifact = self._load(tmp_path, tvars)

        assert artifact.configuration_space["model"] == ["model-a", "model-b"]
        assert artifact.configuration_space["prompt_style"] == ["terse", "verbose"]

    def test_repeated_enum_value_is_rejected(self, tmp_path: Path) -> None:
        tvars = """  - name: model
    type: enum
    domain: [model-a, model-b, model-a]
"""
        with pytest.raises(TVLValidationError) as exc_info:
            self._load(tmp_path, tvars)

        message = str(exc_info.value)
        assert "model" in message
        assert "repeats 'model-a'" in message


class TestIntRangeResolutionGrid:
    """An int range that declares ``resolution`` is a grid, as a float range is (#3241).

    The reference model reads ``[0, 100]`` with resolution 10 as 0, 10, ..., 100.
    """

    _OBJECTIVES = """
objectives:
  - name: accuracy
    direction: maximize
"""

    def _load(self, tmp_path: Path, domain_block: str):
        spec_file = tmp_path / "int-grid.tvl.yml"
        spec_file.write_text(
            "tvars:\n"
            "  - name: ti10\n"
            "    type: int\n"
            "    domain:\n" + domain_block + self._OBJECTIVES
        )
        return load_tvl_spec(spec_path=spec_file)

    def test_int_range_with_resolution_is_the_grid(self, tmp_path: Path) -> None:
        artifact = self._load(tmp_path, "      range: [0, 100]\n      resolution: 10\n")

        entry = artifact.configuration_space["ti10"]
        assert entry == {"type": "int", "low": 0, "high": 100, "step": 10}
        assert discrete_values_for_config_param(entry) == tuple(range(0, 101, 10))

    def test_grid_never_exceeds_upper_bound(self, tmp_path: Path) -> None:
        """Span 25 with step 10 stops at the last multiple not above 25."""
        artifact = self._load(tmp_path, "      range: [0, 25]\n      resolution: 10\n")

        entry = artifact.configuration_space["ti10"]
        assert entry == {"type": "int", "low": 0, "high": 20, "step": 10}
        assert discrete_values_for_config_param(entry) == (0, 10, 20)

    def test_huge_int_range_with_resolution_is_not_materialised(
        self, tmp_path: Path
    ) -> None:
        """A 5e11-point grid is kept as a lazy dict, not expanded (#3241).

        Materialising the list would allocate about 500 billion Python ints.
        Asserted structurally, not by wall-clock time, so a busy runner cannot
        flake it.
        """
        artifact = self._load(
            tmp_path, "      range: [0, 1000000000000]\n      resolution: 2\n"
        )

        entry = artifact.configuration_space["ti10"]
        assert isinstance(entry, dict)
        assert not isinstance(entry, list)
        assert entry == {"type": "int", "low": 0, "high": 10**12, "step": 2}

    def test_random_search_samples_huge_int_grid_without_materialising(
        self, tmp_path: Path
    ) -> None:
        """Sampling the 5e11-point grid must not build it per draw (#3241)."""
        artifact = self._load(
            tmp_path, "      range: [0, 1000000000000]\n      resolution: 2\n"
        )
        optimizer = RandomSearchOptimizer(
            artifact.configuration_space, ["accuracy"], max_trials=5, random_seed=1
        )

        for _ in range(5):
            value = optimizer.suggest_next_trial([])["ti10"]
            assert 0 <= value <= 10**12
            assert value % 2 == 0

    def test_integral_float_resolution_is_accepted(self, tmp_path: Path) -> None:
        """2.0 is an integer step (JSON Schema reads it as one); base loaded it."""
        artifact = self._load(tmp_path, "      range: [0, 10]\n      resolution: 2.0\n")
        assert artifact.configuration_space["ti10"] == {
            "type": "int",
            "low": 0,
            "high": 10,
            "step": 2,
        }

        artifact = self._load(tmp_path, "      range: [0, 10]\n      resolution: 1.0\n")
        assert artifact.configuration_space["ti10"] == (0, 10)

    def test_int_range_resolution_with_inverted_bounds_is_rejected(self) -> None:
        """The schema rejects inverted bounds on load; the domain itself must too."""
        domain = DomainSpec(kind="range", range=(100, 0), resolution=10)

        with pytest.raises(ValueError, match="must not exceed max"):
            domain.to_configuration_space_entry()

    def test_int_range_without_resolution_stays_continuous(
        self, tmp_path: Path
    ) -> None:
        """Control: no resolution keeps the (min, max) range the optimizer samples."""
        artifact = self._load(tmp_path, "      range: [0, 100]\n")

        assert artifact.configuration_space["ti10"] == (0, 100)

    def test_non_integer_resolution_on_int_range_is_rejected(
        self, tmp_path: Path
    ) -> None:
        """The spec check names the TVAR (it used to be a bare ValueError)."""
        with pytest.raises(TVLValidationError, match="'ti10'.*positive integer"):
            self._load(tmp_path, "      range: [0, 100]\n      resolution: 2.5\n")

    def _load_float(self, tmp_path: Path, domain_block: str):
        spec_file = tmp_path / "float-grid.tvl.yml"
        spec_file.write_text(
            "tvars:\n"
            "  - name: tf\n"
            "    type: float\n"
            "    domain:\n" + domain_block + self._OBJECTIVES
        )
        return load_tvl_spec(spec_path=spec_file)

    def test_float_tvar_with_int_looking_bounds_and_fractional_resolution_loads(
        self, tmp_path: Path
    ) -> None:
        """Only an int TVAR gets the int-grid rules; a float TVAR keeps the float grid."""
        artifact = self._load_float(
            tmp_path, "      range: [0, 1]\n      resolution: 0.1\n"
        )

        entry = artifact.configuration_space["tf"]
        assert isinstance(entry, list)
        assert len(entry) == 11
        assert entry[0] == 0.0 and entry[1] == pytest.approx(0.1)
        assert entry[-1] == pytest.approx(1.0)

    def test_float_tvar_integer_bounds_half_resolution_loads(
        self, tmp_path: Path
    ) -> None:
        artifact = self._load_float(
            tmp_path, "      range: [0, 10]\n      resolution: 0.5\n"
        )

        entry = artifact.configuration_space["tf"]
        assert isinstance(entry, list)
        assert len(entry) == 21
        assert entry[-1] == pytest.approx(10.0)

    def test_float_tvar_integer_resolution_stays_a_float_grid(
        self, tmp_path: Path
    ) -> None:
        artifact = self._load_float(
            tmp_path, "      range: [0, 10]\n      resolution: 2\n"
        )

        entry = artifact.configuration_space["tf"]
        assert isinstance(entry, list)
        assert entry == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]


class TestBandAlphaMustBeNumber:
    """A banded objective's alpha must be a real number, not a quoted string (#3243).

    Same rule as ``promotion_policy.alpha``: ``"0.05"`` and booleans are spec
    errors, not values to coerce.
    """

    _SPEC = """
tvars:
  - name: ti10
    type: int
    domain:
      range: [0, 100]
objectives:
  - name: response_length
    band:
      target: [100, 200]
      test: TOST
      alpha: {alpha}
"""

    def _load(self, tmp_path: Path, alpha_literal: str):
        spec_file = tmp_path / "band-alpha.tvl.yml"
        spec_file.write_text(self._SPEC.format(alpha=alpha_literal))
        return load_tvl_spec(spec_path=spec_file)

    def test_quoted_band_alpha_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(TVLValidationError, match="alpha must be a real number"):
            self._load(tmp_path, '"0.05"')

    @pytest.mark.parametrize("alpha_literal", ["true", "false"])
    def test_boolean_band_alpha_is_rejected(
        self, tmp_path: Path, alpha_literal: str
    ) -> None:
        """Booleans fail the type rule, not the (0, 1) range check (true == 1.0)."""
        with pytest.raises(TVLValidationError, match="alpha must be a real number"):
            self._load(tmp_path, alpha_literal)

    def test_numeric_band_alpha_still_loads(self, tmp_path: Path) -> None:
        """Control: the unquoted number is accepted with the same value."""
        artifact = self._load(tmp_path, "0.05")

        obj = artifact.objective_schema.objectives[0]
        assert obj.band_alpha == 0.05


class TestPromotionAlphaMustBeNumber:
    """promotion_policy.alpha must be a real number, not a quoted string (#3243).

    The reference model and the JavaScript SDK reject ``alpha: "0.05"``; the Python
    SDK used to coerce it to 0.05.
    """

    _SPEC = """
objectives:
  - name: accuracy
    direction: maximize
tvars:
  - name: model
    type: enum
    domain: [model-a, model-b]
promotion_policy:
  alpha: {alpha}
  min_effect:
    accuracy: 0.01
"""

    def _load(self, tmp_path: Path, alpha_literal: str):
        spec_file = tmp_path / "alpha.tvl.yml"
        spec_file.write_text(self._SPEC.format(alpha=alpha_literal))
        return load_tvl_spec(spec_path=spec_file)

    def test_quoted_alpha_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(TVLValidationError) as exc_info:
            self._load(tmp_path, '"0.05"')

        assert "alpha" in str(exc_info.value)

    def test_numeric_alpha_still_loads(self, tmp_path: Path) -> None:
        """Control: the unquoted number is accepted with the same value."""
        artifact = self._load(tmp_path, "0.05")

        assert artifact.promotion_policy is not None
        assert artifact.promotion_policy.alpha == 0.05
