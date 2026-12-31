"""Loading TVL modules that use requirements, monitors, responses, realizations."""

from __future__ import annotations

from pathlib import Path

import pytest

from traigent.tvl.models import EvaluationSet, EvaluationSetHoldout
from traigent.tvl.spec_loader import load_tvl_spec
from traigent.utils.exceptions import TVLValidationError

_BASE = """
tvl:
  module: examples.runtime13.release_gate_on_eval_set
tvl_version: "{version}"
environment:
  snapshot_id: "2026-10-16T00:00:00Z"
evaluation_set:
{evaluation_set}
tvars:
  - name: model
    type: enum[str]
    domain: [m_small, m_large]
objectives:
  - name: quality
    direction: maximize
promotion_policy:
  dominance: epsilon_pareto
  alpha: 0.05
  min_effect:
    quality: 0.02
requirements:
  - name: grounded_answers
    kind: rate_bound
    unit: invocation
    violation: {{ checker: "customer:groundedness", label_in: [ungrounded] }}
    max_rate: 0.05
{extra_requirement}
monitors:
  - name: grounded_answers_gate
    requirement: grounded_answers
    phase: promotion
    evidence: {{ source: evaluation_set }}
    decision: {{ method: exact_count_v1 }}
responses:
  - name: grounded_alerts
    rules:
      - {{ id: warn_open, trigger: {{ monitor: grounded_answers_gate, event: episode_opened }}, do: notify, severity: warning }}
{tail}
"""


def _write(tmp_path: Path, **kw: str) -> Path:
    fields = {
        "version": "1.3",
        "evaluation_set": "  dataset: release_gate_on_eval_set_eval",
        "extra_requirement": "",
        "tail": "",
    }
    fields.update(kw)
    path = tmp_path / "spec.tvl.yml"
    path.write_text(_BASE.format(**fields))
    return path


def test_requirements_monitors_responses_load(tmp_path: Path) -> None:
    artifact = load_tvl_spec(spec_path=_write(tmp_path), validate_schema=True)
    assert artifact.evaluation_set == EvaluationSet(
        dataset="release_gate_on_eval_set_eval"
    )


def test_tvl_1_8_sections_load_and_are_kept(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        version="1.8",
        evaluation_set=(
            "  dataset: eval_main\n"
            "  seed: 7\n"
            "  version: 3\n"
            "  examples: 200\n"
            "  holdout:\n"
            "    dataset: eval_holdout\n"
            "    seed: 11\n"
            "    digest: sha256:abc\n"
            "    examples: 50\n"
            "    sealed: true"
        ),
        extra_requirement=(
            "  - name: no_crm_delete\n"
            "    kind: zero_tolerance\n"
            "    unit: invocation\n"
            "    blocks_promotion: true\n"
            "    violation: { pattern: absence, a: { event: tool_call, tool: x } }"
        ),
        tail="realizations:\n  - name: prod_realization\n    target: production",
    )
    artifact = load_tvl_spec(spec_path=path, validate_schema=True)
    ev = artifact.evaluation_set
    assert ev is not None
    assert (ev.dataset, ev.seed, ev.version, ev.examples) == ("eval_main", 7, 3, 200)
    assert ev.holdout == EvaluationSetHoldout(
        dataset="eval_holdout", seed=11, digest="sha256:abc", examples=50, sealed=True
    )


def test_unknown_top_level_key_still_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, tail="not_a_section: 1")
    with pytest.raises(TVLValidationError, match="Unknown top-level sections"):
        load_tvl_spec(spec_path=path, validate_schema=True)


def test_new_sections_must_be_lists(tmp_path: Path) -> None:
    path = _write(tmp_path, tail="realizations: {}")
    with pytest.raises(TVLValidationError, match="realizations"):
        load_tvl_spec(spec_path=path, validate_schema=True)


@pytest.mark.parametrize(
    "evaluation_set",
    [
        "  dataset: d\n  version: x",
        "  dataset: d\n  examples: true",
        "  dataset: d\n  holdout: nope",
        "  dataset: d\n  holdout: {seed: 1}",
        "  dataset: d\n  holdout: {dataset: h, sealed: maybe}",
    ],
)
def test_bad_evaluation_set_extensions_rejected(
    tmp_path: Path, evaluation_set: str
) -> None:
    with pytest.raises(TVLValidationError):
        load_tvl_spec(
            spec_path=_write(tmp_path, evaluation_set=evaluation_set),
            validate_schema=True,
        )


@pytest.mark.parametrize(
    "evaluation_set",
    [
        "  dataset: d\n  version:",
        "  dataset: d\n  examples:",
        "  dataset: d\n  holdout:",
        "  dataset: d\n  holdout: {dataset: h, seed: }",
        "  dataset: d\n  holdout: {dataset: h, digest: }",
        "  dataset: d\n  holdout: {dataset: h, examples: }",
        "  dataset: d\n  holdout: {dataset: h, sealed: }",
    ],
)
def test_present_null_evaluation_set_extension_rejected(
    tmp_path: Path, evaluation_set: str
) -> None:
    with pytest.raises(TVLValidationError):
        load_tvl_spec(
            spec_path=_write(tmp_path, evaluation_set=evaluation_set),
            validate_schema=True,
        )


def test_composites_section_loads(tmp_path: Path) -> None:
    path = _write(tmp_path, tail="composites:\n  - name: grounded_pair")
    artifact = load_tvl_spec(spec_path=path, validate_schema=True)
    assert artifact.evaluation_set == EvaluationSet(
        dataset="release_gate_on_eval_set_eval"
    )


def test_composites_must_be_list(tmp_path: Path) -> None:
    path = _write(tmp_path, tail="composites: {}")
    with pytest.raises(TVLValidationError, match="composites"):
        load_tvl_spec(spec_path=path, validate_schema=True)
