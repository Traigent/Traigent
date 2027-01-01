"""Enhanced metrics tracking for comprehensive evaluation metrics."""

# Traceability: CONC-Layer-Core CONC-Quality-Reliability CONC-Quality-Observability FUNC-EVAL-METRICS REQ-EVAL-005 SYNC-OptimizationFlow

import math
import os
import re
import statistics
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, cast

from traigent._version import get_version

# The backend ``MeasuresDict`` ceiling (≤ 50 total keys) is the single source of
# truth for the per-trial metric cardinality cap. It lives in
# ``traigent.knobs.telemetry`` (which has no evaluators dependency, so importing
# it here is cycle-free) and is reused by ``merge_composite_measures`` for the
# pre-merge path; this aggregation path mirrors the SAME semantics — user keys
# are truncated, evaluator keys are never dropped.
from traigent.knobs.telemetry import TOTAL_MEASURES_CEILING
from traigent.utils.env_config import is_truthy
from traigent.utils.logging import get_logger
from traigent.utils.numeric_validation import validate_token_count

# Initialize logger first
logger = get_logger(__name__)

#: Wire contract for user-supplied metric KEY names. This MUST stay byte-for-byte
#: identical to ``traigent.cloud.dtos.MeasuresDict.KEY_PATTERN`` (dtos.py:250):
#: a user key that the evaluator unpacks but the ``MeasuresDict`` wire contract
#: later rejects is the exact Unicode-identifier bypass we are closing — the key
#: would ride into ``result.metrics`` and then either be dropped at submission or
#: smuggled through the backward-compat catch unvalidated. We deliberately do NOT
#: import ``MeasuresDict`` here (the cloud layer must not be a dependency of the
#: evaluators layer); the duplication is pinned by
#: ``test_user_metric_pattern_matches_measuresdict_pattern`` so any drift fails a
#: test rather than silently reopening the bypass. ``re.ASCII`` keeps ``\w`` to
#: ``[A-Za-z0-9_]`` so Unicode identifiers (e.g. ``"π_metric"``) are rejected.
USER_METRIC_KEY_PATTERN: re.Pattern[str] = re.compile(r"^[a-zA-Z_]\w*\Z", re.ASCII)

# Expose TOKENCOST availability and backward compatibility functions for tests
try:
    from traigent.utils.cost_calculator import (
        TOKENCOST_AVAILABLE as _TOKENCOST_AVAILABLE,
    )
    from traigent.utils.cost_calculator import (
        calculate_completion_cost,
        calculate_prompt_cost,
    )
except Exception:
    _TOKENCOST_AVAILABLE = False
    calculate_prompt_cost = None  # type: ignore[assignment]
    calculate_completion_cost = None  # type: ignore[assignment]

TOKENCOST_AVAILABLE = _TOKENCOST_AVAILABLE

from traigent.utils.response_timing import recorded_response_time_ms  # noqa: E402

REPORTED_COST_PLAUSIBILITY_FLOOR_RATIO = 0.5

# Provenance tags for ``CostMetrics.cost_source`` (#2505).
COST_SOURCE_PROVIDER_BILLED = "provider_billed"
COST_SOURCE_SELF_REPORTED = "self_reported"
COST_SOURCE_TABLE = "table"
COST_SOURCE_MIXED = "mixed"

#: Evaluator/tracker-computed metric keys that user-supplied per-example metrics
#: (e.g. the ``(output, metrics_dict)`` tuple channel) MUST NEVER overwrite,
#: at ANY merge or aggregation site, regardless of merge ordering or
#: ``setdefault`` timing. Derived from what actually lands in a trial's metrics:
#:
#: * the metric registry built-ins (``BaseEvaluator._metric_registry``):
#:   ``accuracy``, ``success_rate``, ``error_rate``, ``avg_output_length``,
#:   ``cost``, ``latency`` (plus the per-example ``success`` flag);
#: * ``MetricsTracker.format_for_backend`` outputs: ``score``, ``accuracy``,
#:   ``duration``, ``input_tokens``, ``output_tokens``, ``total_tokens``,
#:   ``response_time_ms``, ``cost`` (per-trial TOTAL),
#:   ``cost_per_example_mean``, ``cost_unpriced``, ``tokens_estimated``,
#:   ``total_examples``, ``successful_examples``, ``tokens_per_second``;
#: * the LLM aggregation (``_aggregate_llm_metrics``): ``prompt_tokens``,
#:   ``completion_tokens``, ``total_tokens``, ``input_cost``, ``output_cost``,
#:   ``total_cost``, ``cost_unpriced``, ``avg_response_time``,
#:   ``avg_response_time_ms``;
#: * standard/LLM per-example keys and lifecycle counters: ``input_cost``,
#:   ``output_cost``, ``total_cost``, ``examples_attempted``,
#:   ``examples_consumed``, ``execution_time_ms``.
RESERVED_METRIC_KEYS: frozenset[str] = frozenset(
    {
        # Metric-registry built-ins + per-example success flag.
        "accuracy",
        "success",
        "success_rate",
        "error_rate",
        "avg_output_length",
        "cost",
        # Per-example MEAN cost, surfaced alongside the per-trial TOTAL ``cost``
        # (finding T2). Reserved so a user tuple key cannot overwrite it and it is
        # never dropped under the measures ceiling.
        "cost_per_example_mean",
        # True iff any measured example in the trial had cost that could not be
        # priced -- unknown spend recorded as $0, not verified-free $0 (#1597,
        # #1741). Reserved so a user tuple key cannot overwrite it and it is
        # never dropped under the measures ceiling.
        "cost_unpriced",
        # True iff any measured example carried no captured usage, so the
        # trial's cost is unknown rather than $0 (#2517). Reserved like
        # ``cost_unpriced``.
        "cost_unmeasured",
        # Known-spend floor reported when ``cost_unmeasured`` (#2517).
        "cost_lower_bound",
        # Fraction of cost-measured examples billed by the provider (#2505).
        "cost_provider_billed_fraction",
        # True iff any measured example's token counts were fabricated from
        # character length rather than captured usage (#2263). Reserved so a
        # user tuple key can never overwrite it and it is never dropped under
        # the measures ceiling.
        "tokens_estimated",
        "latency",
        "score",
        # Diagnostic: the built-in exact-match scorer recorded alongside a custom
        # scoring_function that owns the objective (issue #1845). Reserved so it
        # is never dropped under the measures ceiling nor overwritten by a
        # user-supplied tuple key of the same name.
        "exact_match_default",
        # Diagnostic: fraction of a config's outputs that are empty or
        # whitespace-only (issue #1851). Computed by the evaluator on EVERY trial
        # (metadata-free complement to the finish_reason guard, #1809). Reserved
        # so a user tuple key named ``empty_output_rate`` cannot overwrite the
        # evaluator's value and it is never sacrificed to the measures ceiling —
        # portals/harnesses gate on it, so it must always survive to the trial.
        "empty_output_rate",
        # Diagnostic: fraction of a config's examples whose provider response
        # carried a truncated finish/stop reason -- OpenAI/LiteLLM "length",
        # Anthropic "max_tokens", Gemini "MAX_TOKENS" (issue #1809). Reasoning
        # models spend hidden thinking tokens against max_tokens before any
        # answer text, so a cap sized for a non-reasoning model silently
        # truncates the answer and the accuracy comparison measures an
        # artifact. Reserved for the same reasons as ``empty_output_rate``.
        "truncated_output_rate",
        # format_for_backend / summary outputs.
        "duration",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "response_time_ms",
        "total_examples",
        "successful_examples",
        "tokens_per_second",
        # LLM aggregation + per-example cost/token detail.
        "prompt_tokens",
        "completion_tokens",
        "input_cost",
        "output_cost",
        "total_cost",
        "avg_response_time",
        "avg_response_time_ms",
        # Lifecycle counters / timing.
        "examples_attempted",
        "examples_consumed",
        "execution_time_ms",
        # Surrogate (pre-screen) evaluator: a cheap SECOND scorer injected by the
        # trial lifecycle into per-example + aggregate metrics. Reserving it means
        # (a) a user tuple key named ``surrogate_score`` cannot overwrite it, and
        # (b) it is never sacrificed to the TOTAL_MEASURES_CEILING user-key cap —
        # so a run with 50 user metrics still submits the surrogate score.
        "surrogate_score",
        # TRANSPORT-reserved: the submission lane passes the measures array and
        # summary_stats object THROUGH the metrics dict and extracts them BY NAME
        # in ``trial_operations._extract_measures_from_metrics``; the submission
        # validator ``validators._validate_metrics_no_misplaced_fields`` HARD-
        # rejects either name inside a metrics dict. A user tuple key with one of
        # these names is wire-valid (identifier + numeric) and would otherwise
        # ride into metrics and break submission — and the caps must never drop
        # the system's own transport entries. Reserving them skips user keys with
        # these names (WARNING) at merge.
        "measures",
        "summary_stats",
    }
)


def is_reserved_metric_key(key: str) -> bool:
    """Return ``True`` if ``key`` is an evaluator/tracker-computed metric.

    User-supplied per-example metrics must never overwrite a reserved key; see
    :data:`RESERVED_METRIC_KEYS`.
    """
    return key in RESERVED_METRIC_KEYS


#: Default fraction of empty/whitespace-only outputs a config may have before the
#: evaluator surfaces a run-level warning (issue #1851). An empty output at any
#: meaningful rate signals truncation, output-parsing failure, or refusals — the
#: accuracy comparison is then measuring an artifact, not the config knobs. The
#: warning fires strictly ABOVE this threshold (``rate > threshold``).
EMPTY_OUTPUT_RATE_WARNING_THRESHOLD: float = 0.10


def output_is_empty(output: Any) -> bool:
    """Return ``True`` if ``output`` is effectively empty (issue #1851).

    An output is empty when it is ``None`` or its string form is blank /
    whitespace-only. This is the metadata-free signal that catches truncation,
    output-parsing failures, and refusals even when the user's own function
    makes the LLM call and returns only a string (complement to #1809).
    """
    return output is None or not str(output).strip()


def compute_empty_output_rate(outputs: Sequence[Any]) -> float:
    """Fraction of ``outputs`` that are empty or whitespace-only (issue #1851).

    ``empty_output_rate == mean(output is None or not str(output).strip())`` over
    the trial's per-example outputs. Returns ``0.0`` for an empty sequence (no
    outputs means no empties to report, not a divide-by-zero).
    """
    if not outputs:
        return 0.0
    empty = sum(1 for output in outputs if output_is_empty(output))
    return empty / len(outputs)


#: Provider finish/stop-reason values that mean "hit the length cap, not a
#: natural stop" (issue #1809). OpenAI/LiteLLM/most OpenAI-compatible APIs use
#: "length"; Anthropic's ``stop_reason`` uses "max_tokens"; Gemini's
#: ``finish_reason`` uses "MAX_TOKENS" (matched case-insensitively below).
TRUNCATED_FINISH_REASONS: frozenset[str] = frozenset({"length", "max_tokens"})


def finish_reason_is_truncated(finish_reason: str | None) -> bool:
    """Return ``True`` if ``finish_reason`` means the output was cut off (#1809).

    Reasoning models (gemini-2.5/3.x, gpt-5, o-series) spend hidden reasoning
    tokens against ``max_tokens`` before any answer text, so a cap sized for a
    non-reasoning model truncates the answer mid-output. The trial then scores
    as a measurement artifact rather than on the config's real capability.
    """
    if not finish_reason:
        return False
    return finish_reason.strip().lower() in TRUNCATED_FINISH_REASONS


def compute_truncated_output_rate(example_metrics: Sequence[Any]) -> float:
    """Fraction of examples with a detected truncated ``finish_reason`` (#1809).

    The denominator is examples that carried a recognizable finish/stop
    reason at all, not every example in the trial: privacy mode, a plain
    string return with no captured provider response, or an unrecognized
    response shape leaves ``finish_reason`` unset, and counting those as
    "not truncated" would understate the rate with a signal that was never
    actually available. Returns ``0.0`` when no example has a finish_reason
    (nothing to report, not a divide-by-zero).
    """
    reasons = [
        metric.finish_reason for metric in example_metrics if metric.finish_reason
    ]
    if not reasons:
        return 0.0
    truncated = sum(1 for reason in reasons if finish_reason_is_truncated(reason))
    return truncated / len(reasons)


def _skip_user_metric(
    key: str,
    value: Any,
    target: dict[str, Any],
    context: str,
    extra_reserved: frozenset[str],
) -> bool:
    if key in target:
        return True
    if is_reserved_metric_key(key) or key in extra_reserved:
        logger.debug(
            "Skipping reserved metric %r (%s): evaluator-computed key, "
            "cannot be overwritten",
            key,
            context,
        )
        return True
    if isinstance(value, bool) or value is None:
        return True
    return False


def aggregate_user_custom_metrics(
    target: dict[str, Any],
    example_metric_dicts: Sequence[dict[str, Any]],
    *,
    context: str,
    extra_reserved: frozenset[str] = frozenset(),
) -> None:
    """Mean-aggregate non-reserved user keys across examples into ``target``.

    Shared by both the ``SimpleScoringEvaluator`` trial-aggregation path and
    ``MetricsTracker._aggregate_user_custom_metrics`` so the tuple-return
    metrics channel surfaces user keys identically on every public evaluator.

    Semantics (fail-closed):

    * a key in :data:`RESERVED_METRIC_KEYS` OR in ``extra_reserved`` is skipped
      (the evaluator's own computed value wins). ``extra_reserved`` carries the
      runtime-only evaluator-computable names (registered custom metrics and
      RAGAS metrics such as ``context_precision``) that the static frozenset
      cannot enumerate, so a user tuple key with one of those names cannot
      overwrite the evaluator's value;
    * a key already present in ``target`` is left untouched (never clobbered);
    * non-numeric / non-finite / ``bool`` values are skipped (the wire channel
      carries finite numbers only);
    * the resulting ``target`` is capped at :data:`TOTAL_MEASURES_CEILING`
      TOTAL keys — only USER keys are truncated, deterministically in sorted
      order, with the drop warning-logged; evaluator keys are never dropped,
      mirroring ``merge_composite_measures``.

    Logging split: reserved-key SKIPS here log at ``DEBUG``. This shared pass is
    fed evaluator-INTERNAL dicts (e.g. the local lane's per-example
    ``custom_metrics``, which carry injected ``input_cost`` / ``total_cost`` /
    token keys), so a reserved-key collision here is dominated by the evaluator's
    own keys, not a user mistake — warning on it would lie. The per-example
    ``BaseEvaluator._merge_user_metrics`` (which sees the GENUINELY user-supplied
    tuple dict) keeps the ``WARNING`` for the same condition.
    """
    values_by_key: dict[str, list[float]] = {}
    for metric in example_metric_dicts:
        if not metric:
            continue
        for key, value in metric.items():
            if _skip_user_metric(key, value, target, context, extra_reserved):
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(numeric):
                continue
            values_by_key.setdefault(key, []).append(numeric)

    means = {
        key: sum(values) / len(values)
        for key, values in values_by_key.items()
        if values
    }
    _merge_capped_user_means(target, means, context=context)


def _merge_capped_user_means(
    target: dict[str, Any],
    user_means: dict[str, float],
    *,
    context: str,
) -> None:
    """Merge ``user_means`` into ``target`` under the total-key ceiling.

    Only user keys are truncated (deterministic sorted order, warning-logged);
    evaluator keys already in ``target`` are never dropped.
    """
    if not user_means:
        return
    budget = TOTAL_MEASURES_CEILING - len(target)
    ordered_keys = sorted(user_means)
    if budget <= 0:
        logger.warning(
            "%s: trial metrics already at the %d-key ceiling; ALL %d "
            "user metric(s) dropped: %s",
            context,
            TOTAL_MEASURES_CEILING,
            len(ordered_keys),
            ordered_keys[:10],
        )
        return
    if len(ordered_keys) > budget:
        kept = ordered_keys[:budget]
        dropped = ordered_keys[budget:]
        logger.warning(
            "%s: user metrics would exceed the %d-key ceiling; %d user key(s) "
            "dropped deterministically: %s",
            context,
            TOTAL_MEASURES_CEILING,
            len(dropped),
            dropped[:10],
        )
        ordered_keys = kept
    for key in ordered_keys:
        target[key] = user_means[key]


def enforce_user_metric_ceiling(
    target: dict[str, Any],
    *,
    context: str,
    extra_reserved: frozenset[str] = frozenset(),
) -> None:
    """Clamp ``target`` to :data:`TOTAL_MEASURES_CEILING` TOTAL keys in place.

    The cap mirrors ``merge_composite_measures``: only NON-reserved (user) keys
    are dropped — deterministically, in sorted order, warning-logged — so the
    reserved evaluator-computed keys are never sacrificed to fit the ceiling.
    ``extra_reserved`` extends the static :data:`RESERVED_METRIC_KEYS` with the
    evaluator's runtime-only computable names (registry + RAGAS), so an
    evaluator-computed key like ``context_precision`` is never mistaken for a
    droppable user key. This is the authoritative cap for a lane whose user keys
    arrive via an intermediate dict (e.g. the local lane's
    ``comprehensive_metrics``), where capping the intermediate dict alone cannot
    bound the final union.
    """
    if len(target) <= TOTAL_MEASURES_CEILING:
        return
    user_keys = sorted(
        k for k in target if not is_reserved_metric_key(k) and k not in extra_reserved
    )
    overflow = len(target) - TOTAL_MEASURES_CEILING
    if overflow <= 0:
        return
    # Drop the LAST `overflow` user keys (deterministic sorted order); reserved
    # keys are never eligible for dropping.
    droppable = user_keys[len(user_keys) - min(overflow, len(user_keys)) :]
    for key in droppable:
        del target[key]
    if droppable:
        logger.warning(
            "%s: trial metrics exceeded the %d-key ceiling; %d user key(s) "
            "dropped deterministically: %s",
            context,
            TOTAL_MEASURES_CEILING,
            len(droppable),
            droppable[:10],
        )
    if len(target) > TOTAL_MEASURES_CEILING:
        # All remaining overflow is reserved keys (never dropped): the evaluator
        # itself produced more than the ceiling. Surface loudly; do not silently
        # exceed the contract by dropping computed keys.
        logger.warning(
            "%s: %d reserved evaluator key(s) leave the trial metrics above the "
            "%d-key ceiling; reserved keys are never dropped",
            context,
            len(target) - TOTAL_MEASURES_CEILING,
            TOTAL_MEASURES_CEILING,
        )


@dataclass
class TokenMetrics:
    """Token usage metrics for a single evaluation."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    # True when these counts were FABRICATED from character length
    # (``LocalEvaluator._estimate_string_tokens``, Traigent#2263) rather than
    # captured from a real provider response. A run whose optimized function
    # returns a plain string with no captured LLM usage still needs SOME
    # length-derived number for privacy-mode cost estimation, but that number
    # must stay distinguishable from a measured one downstream -- an
    # estimated-tokens row is not a smaller real bill, it is a guess with no
    # bill behind it at all. Consumers (trial/result aggregation, cost
    # pricing) must treat this as "not real usage", never merge it into the
    # same fields as a measured count without a flag.
    estimated: bool = False
    # True when the provider reported a count that failed validation
    # (negative, bool, float, string, absurdly large: Traigent#3252). The
    # counts above are then zero, but zero here means UNKNOWN, not "free":
    # cost must not be estimated from text and must stay unmeasured.
    invalid: bool = False

    def __post_init__(self) -> None:
        # Ensure non-negative values and handle None
        self.input_tokens = max(0, self.input_tokens or 0)
        self.output_tokens = max(0, self.output_tokens or 0)
        self.total_tokens = self.input_tokens + self.output_tokens


def _checked_tokens(
    input_raw: Any, output_raw: Any, total_raw: Any = None
) -> TokenMetrics:
    """Build ``TokenMetrics`` from provider-reported counts, failing closed.

    ``None`` means "not reported". A missing total is derived. When exactly one
    of input/output is missing the usage is incomplete and would be priced on
    the reported side only, so it is unknown (``invalid``) unless the reported
    total equals the reported side (e.g. input-only endpoints that report
    ``prompt_tokens == total_tokens``). Any other value must pass
    ``validate_token_count``; if one does not (negative, bool, float, string,
    absurdly large), the whole usage is unknown: an empty ``TokenMetrics`` is
    returned so nothing invalid is stored or priced (Traigent#3252).
    """
    counts: list[int] = []
    for raw in (input_raw, output_raw, total_raw):
        if raw is None:
            counts.append(0)
            continue
        valid = validate_token_count(raw)
        if valid is None:
            logger.warning(
                "Ignoring invalid provider token count of type %s; "
                "treating usage as unknown",
                type(raw).__name__,
            )
            return TokenMetrics(invalid=True)
        counts.append(valid)
    input_tokens, output_tokens, total_tokens = counts
    if (input_raw is None) != (output_raw is None):
        known = output_tokens if input_raw is None else input_tokens
        if total_raw is None or total_tokens != known:
            logger.warning(
                "Provider usage reported only one of input/output tokens "
                "without a matching total; treating usage as unknown"
            )
            return TokenMetrics(invalid=True)
    return TokenMetrics(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens or input_tokens + output_tokens,
    )


@dataclass
class ResponseMetrics:
    """Response time metrics for a single evaluation."""

    response_time_ms: float = 0.0
    #: True when ``response_time_ms`` is the agent's own valid report.
    response_time_reported: bool = False
    first_token_ms: float | None = None
    tokens_per_second: float | None = None

    def __post_init__(self) -> None:
        # Ensure non-negative response time
        self.response_time_ms = max(0.0, self.response_time_ms or 0.0)
        if self.first_token_ms is not None:
            self.first_token_ms = max(0.0, self.first_token_ms)
        if self.tokens_per_second is not None:
            self.tokens_per_second = max(0.0, self.tokens_per_second)


@dataclass
class CostMetrics:
    """Cost metrics for a single evaluation."""

    input_cost: float = 0.0
    output_cost: float = 0.0
    total_cost: float = 0.0
    # True when non-strict cost accounting could not price the model at all
    # (litellm + custom pricing + Traigent's builtin fallback all missed) and
    # ``total_cost`` was recorded as 0.0 despite non-zero token usage (#1597).
    # This is distinct from a model that is legitimately free/self-hosted —
    # those resolve to a real (known) 0.0 price and never set this flag.
    # Consumers (trial/result aggregation) must treat this as "unknown spend",
    # not "verified free".
    unpriced: bool = False
    # True when the call reported cached prompt tokens but the price table has
    # no usable cached-input rate for the model, so those tokens were priced at
    # the full input rate: ``total_cost`` is an upper bound, never an
    # undercount (Traigent#3253).
    cache_rate_unknown: bool = False
    # True when ``total_cost`` came from a local/LiteLLM price-table estimate
    # (``_hidden_params['response_cost']`` used as a fallback) rather than an
    # explicit provider-reported charge (``response.cost`` or ``usage.cost``,
    # including an explicit $0). Callers that need the observed charge, not a
    # derived one, should treat this flag as provenance, not as "unpriced"
    # (#2274). Distinct from ``unpriced``, which means no price was found at
    # all.
    cost_estimated: bool = False
    # True when ``total_cost`` is an explicit provider-reported charge, so it
    # is authoritative EVEN WHEN IT IS EXACTLY 0.0 (a provider telling us the
    # call was free). Every downstream "did we find a cost?" test used to be
    # ``total_cost > 0``, which cannot distinguish "provider said $0" from
    # "nothing reported a cost", and so silently replaced an explicit $0 with
    # a price-table estimate -- the exact inversion of the precedence this
    # module documents (#2274). Carry this flag, not the magnitude, wherever
    # that question is asked.
    cost_explicit: bool = False
    # Where ``total_cost`` came from (#2505): ``"provider_billed"`` (the
    # provider's own ``usage.cost`` charge, exempt from the plausibility
    # floor), ``"self_reported"`` (caller/response-injected cost: keeps the
    # floor), ``"table"`` (price-table figure) or ``"mixed"`` (a row combined
    # from calls with different sources). ``None`` means unknown and is treated
    # like ``"self_reported"``: only ``"provider_billed"`` skips the floor.
    cost_source: str | None = None
    # True when NO usage was captured for this example, so ``total_cost`` is the
    # absence of a measurement, not a measured $0 (Traigent#2517). A zero here is
    # a placeholder and must never be summed, averaged, ranked, displayed or
    # persisted as spend. Distinct from ``unpriced`` (usage WAS captured but no
    # price table covers the model) and from a genuinely free model (a real,
    # measured 0.0 never sets this).
    unmeasured: bool = False
    # Spend that IS known even though ``unmeasured`` is True: a judge or
    # evaluator call folded into an example whose own agent call reported no
    # usage. It is never added to ``total_cost`` (that would present a partial
    # total as complete); trial aggregation reports it as ``cost_lower_bound``.
    known_cost: float = 0.0

    def __post_init__(self) -> None:
        # Ensure non-negative costs and handle None
        self.input_cost = max(0.0, self.input_cost or 0.0)
        self.output_cost = max(0.0, self.output_cost or 0.0)
        self.total_cost = self.input_cost + self.output_cost


def is_cost_value_key(key: Any, *, sdk_evaluation_cost: bool = False) -> bool:
    """Only SDK cost fields; arbitrary user metrics retain their ownership."""
    return key in ("cost", "input_cost", "output_cost", "total_cost") or (
        sdk_evaluation_cost and key == "evaluation_cost"
    )


def enforce_unknown_cost_invariant(
    mapping: dict[Any, Any],
    *,
    unknown: bool | None = None,
    floor: float | None = None,
    nullify: bool = False,
    sdk_evaluation_cost: bool = False,
) -> bool:
    """The one emit-boundary rule for unknown cost (#2444).

    A row or aggregate whose cost is unknown (unmeasured OR unpriced) carries NO
    numeric value in any cost field -- ``cost``, ``total_cost``, ``input_cost``,
    ``output_cost`` and SDK-produced ``evaluation_cost`` -- only the
    ``cost_unmeasured`` flag plus the exact known floor in ``cost_lower_bound``.
    Unknown is not $0 and a partial sum is not the cost.

    ``unknown`` defaults to the mapping's own ``cost_unmeasured`` flag.  Cost
    fields are removed (or set to ``None`` with ``nullify=True``, for schemas that
    require the key).  ``floor`` raises ``cost_lower_bound`` when larger.
    Returns True when the invariant was applied.
    """
    if unknown is None:
        unknown = bool(mapping.get("cost_unmeasured"))
    if not unknown:
        return False
    for key in [
        k
        for k in mapping
        if is_cost_value_key(k, sdk_evaluation_cost=sdk_evaluation_cost)
    ]:
        if nullify:
            mapping[key] = None
        else:
            del mapping[key]
    mapping["cost_unmeasured"] = 1.0
    existing = mapping.get("cost_lower_bound")
    best = max(
        float(floor or 0.0),
        float(existing) if isinstance(existing, (int, float)) else 0.0,
    )
    if best > 0:
        mapping["cost_lower_bound"] = best
    return True


_COST_DESCRIBE_KEYS = ("input_cost", "output_cost", "total_cost")


@dataclass
class ExampleMetrics:
    """Complete metrics for a single example evaluation."""

    tokens: TokenMetrics = field(default_factory=TokenMetrics)
    response: ResponseMetrics = field(default_factory=ResponseMetrics)
    cost: CostMetrics = field(default_factory=CostMetrics)
    success: bool = True
    error: str | None = None
    custom_metrics: dict[str, Any] = field(default_factory=dict)
    # True only when the SDK inserted this row's evaluation_cost. User values
    # win collisions and are never withdrawn by the unknown LLM-cost rule.
    sdk_evaluation_cost: bool = field(default=False, kw_only=True)
    # Custom-metric names this row could not measure (a non-objective metric
    # function returned NaN/inf, Traigent#2950). Summary statistics skip the row
    # for these keys instead of counting a fabricated 0.
    unmeasured_custom_keys: set[str] = field(default_factory=set, kw_only=True)
    # ``LocalEvaluator`` sets this from the dataset's expected-output contract.
    # A false value means the built-in exact-match accuracy is not meaningful
    # for this row (for example, the expected output is blank), so formatter
    # aggregations must not put it in the built-in accuracy denominator. It
    # defaults to true for tracker callers that do not have dataset context.
    accuracy_eligible: bool = True
    # ``LocalEvaluator`` sets this when the row had a gold value but built-in
    # accuracy could not be computed (e.g. no output to compare). The row is
    # then UNMEASURED for accuracy: it is left out of the accuracy denominator
    # and never gets a success-derived 1.0 (#2495).
    accuracy_unavailable: bool = False
    # Explicit measurement provenance: ``LocalEvaluator`` sets this when the
    # built-in exact-match accuracy was declared and applied to this row's
    # attempt. Only such a row can count as a miss when the attempt failed.
    # A row with neither an accuracy value nor this provenance is UNMEASURED:
    # success alone never implies a hit.
    accuracy_builtin: bool = False
    # True when the row's ``accuracy`` was written by a metric function or a
    # returned mapping. A supplied value wins over exact match and over the
    # failed-attempt zero.
    accuracy_supplied: bool = False
    # True (the default) when ``tokens``/``cost``/``response`` were actually
    # extracted or estimated from a real provider response. False marks an
    # example whose zeros are the ABSENCE of a measurement, not a measured
    # zero -- the sole producer today is
    # ``LocalEvaluator._extract_llm_metrics_for_output``'s ``output is None``
    # guard: the decorated function raised before producing any output at
    # all, so nothing was ever extracted and every field is a placeholder
    # default, not a recorded value.
    #
    # This is DISTINCT from ``success``: an example can be UNSUCCESSFUL
    # (errored) yet still ``measured=True`` when the provider call itself
    # returned a response before something downstream (parsing, scoring,
    # the eval harness) raised -- that real cost/tokens/latency must be
    # counted (Traigent#1964). ``measured=False`` is reserved for the
    # genuinely-no-response case.
    #
    # Aggregation (``MetricsTracker.aggregate_metrics``, ``format_for_backend``,
    # ``format_as_summary_stats``) and ``BaseEvaluator._compute_cost`` MUST
    # exclude ``measured=False`` rows from MEAN/median/std token, cost, and
    # response-time statistics -- including them silently averages in zeros
    # for examples that were never measured at all, understating the true
    # per-example cost/latency/tokens the same way the pre-#1964
    # "successful examples only" filter did, just in the opposite direction
    # (Traigent#2160 sol re-review, third DO_NOT_MERGE round). Sums (e.g. the
    # per-trial TOTAL ``cost`` key) are numerically unaffected either way --
    # a zero contributes nothing to a sum -- but are filtered too, for
    # consistency and so the denominator implied by a later mean/sum
    # cross-check never disagrees with what was actually measured.
    #
    # Defaults to ``True`` so every existing construction site (tests, the
    # LangChain/OpenAI/Anthropic/dict response handlers, direct
    # ``ExampleMetrics(...)`` calls elsewhere in the codebase) keeps its
    # current behavior unless it explicitly opts out.
    measured: bool = True
    # Prompt-cache usage for this example (Traigent#2069). ``cache_read_tokens``
    # is input tokens served from the provider cache; ``cache_total_input_tokens``
    # is every input token the provider invoiced (fresh + cache read + cache
    # write), i.e. the hit-rate denominator. ``None`` means the provider did not
    # report cache usage -- UNKNOWN, never a measured zero.
    cache_read_tokens: int | None = None
    cache_total_input_tokens: int | None = None
    # Per-call/per-model token+cost attribution reported via
    # ``__traigent_meta__["calls"]`` (``with_usage(model_costs=...)``) for
    # multi-model / multi-step agents (Traigent#1598). Each entry is
    # ``{"model", "input_tokens", "output_tokens", "cost"}``. Empty when the
    # caller did not report a per-call breakdown -- the example still has its
    # normal blended ``tokens``/``cost`` above either way.
    call_breakdown: list[dict[str, Any]] = field(default_factory=list)
    # Raw provider finish/stop reason for this example's LLM response (issue
    # #1809), e.g. OpenAI/LiteLLM "length", Anthropic "max_tokens", Gemini
    # "MAX_TOKENS", or a natural "stop". ``None`` when the response handler
    # chain found no such signal (privacy mode, a plain string return, or a
    # response shape none of the handlers recognize) -- never fabricated.
    # See :func:`finish_reason_is_truncated` for the truncation predicate.
    finish_reason: str | None = None

    @property
    def cost_measured(self) -> bool:
        """True when this example's cost is a real measurement (Traigent#2517).

        ``measured`` answers "was anything extracted"; this answers the narrower
        "is ``cost.total_cost`` spend rather than a placeholder zero". Cost
        aggregation, ranking and display must filter on this, never on the
        magnitude of ``total_cost``. Usage that no price table covers
        (``cost.unpriced``) is not a measured cost either: its ``$0`` is the
        absence of a price. Whatever part WAS priced stays a floor.
        """
        return self.measured and not self.cost.unmeasured and not self.cost.unpriced


class MetricsTracker:
    """Tracks and aggregates metrics across multiple evaluations."""

    def __init__(self) -> None:
        self.example_metrics: list[ExampleMetrics] = []
        self.start_time: float | None = None
        self.end_time: float | None = None
        # Captured LLM spend no example row could own (a call made outside any
        # example's capture scope, #2444): the trial's cost is then unmeasured,
        # and the exact priced part is kept only in the known-spend floor.
        self.unattributed_spend: bool = False
        self.unattributed_known_cost: float = 0.0

    def start_tracking(self) -> None:
        """Start tracking metrics."""
        self.start_time = time.time()
        self.example_metrics = []

    def add_example_metrics(self, metrics: ExampleMetrics) -> None:
        """Add metrics for a single example."""
        if metrics is None:
            logger.warning(
                "Attempted to add None metrics, creating empty metrics instead"
            )
            # No real measurement exists for this example -- mark it so
            # aggregation excludes its placeholder zeros from mean/median/std
            # cost, token, and response-time statistics (see
            # `ExampleMetrics.measured`).
            metrics = ExampleMetrics(measured=False)
        elif not isinstance(metrics, ExampleMetrics):
            logger.error(
                f"Invalid metrics type: {type(metrics)}. Expected ExampleMetrics"
            )
            return
        self.example_metrics.append(metrics)

    def end_tracking(self) -> None:
        """End tracking and calculate duration."""
        self.end_time = time.time()

    def aggregate_call_breakdown(self) -> list[dict[str, Any]]:
        """Aggregate per-call cost breakdowns into a per-trial, per-model total.

        Sums the ``call_breakdown`` entries every example in this trial
        reported via ``__traigent_meta__["calls"]`` (Traigent#1598), grouped
        by ``model``, across every example -- not just successful ones, since
        a call that errored downstream can still have burned real tokens.

        Returns:
            ``[{"model", "input_tokens", "output_tokens", "cost", "calls"},
            ...]`` sorted by model name, one entry per distinct model seen.
            Empty when no example reported a per-call breakdown -- callers
            must not treat that as "zero cost", only as "no attribution was
            reported" (the example's own blended ``cost``/``tokens`` still
            hold the real spend).
        """
        totals: dict[str, dict[str, Any]] = {}
        for example_metric in self.example_metrics:
            for call in example_metric.call_breakdown:
                model = call.get("model")
                if not model:
                    continue
                entry = totals.setdefault(
                    model,
                    {
                        "model": model,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cost": 0.0,
                        "calls": 0,
                    },
                )
                entry["input_tokens"] += int(call.get("input_tokens", 0) or 0)
                entry["output_tokens"] += int(call.get("output_tokens", 0) or 0)
                entry["cost"] += float(call.get("cost", 0.0) or 0.0)
                entry["calls"] += 1

        return [totals[model] for model in sorted(totals)]

    def aggregate_cache_usage(self) -> dict[str, Any]:
        """Per-trial cached input tokens and cache-hit rate (Traigent#2069).

        ``cached_input_tokens`` sums cache reads over the measured examples and
        ``cache_hit_rate`` is cached / total input tokens. Both are ``None``
        (unknown) when no example was measured, or when ANY measured example did
        not report cache usage: a partial sum is a floor, not the trial's figure,
        and unknown is never reported as zero.
        """
        rows = [m for m in self.example_metrics if m.measured]
        unknown: dict[str, Any] = {"cached_input_tokens": None, "cache_hit_rate": None}
        if not rows or any(
            m.cache_read_tokens is None or m.cache_total_input_tokens is None
            for m in rows
        ):
            return unknown
        cached = sum(int(m.cache_read_tokens or 0) for m in rows)
        total = sum(int(m.cache_total_input_tokens or 0) for m in rows)
        return {
            "cached_input_tokens": cached,
            "cache_hit_rate": (cached / total) if total > 0 else None,
        }

    def get_duration(self) -> float:
        """Get total duration in seconds."""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0.0

    def calculate_statistics(
        self, values: Sequence[int | float]
    ) -> dict[str, float | None]:
        """Calculate mean, median, and std for a list of values.

        ``std`` is the sample standard deviation and is ``None`` when fewer than
        two values exist (undefined, like pandas' NaN), not a fake 0.0 (#3226).
        """
        if not values:
            return {"mean": 0.0, "median": 0.0, "std": None}

        # Filter out None values and ensure all are float
        clean_values = []
        for v in values:
            if v is not None:
                try:
                    clean_values.append(float(v))
                except (TypeError, ValueError) as e:
                    logger.warning(f"Skipping invalid value {v}: {e}")

        if not clean_values:
            return {"mean": 0.0, "median": 0.0, "std": None}

        try:
            mean_val = statistics.mean(clean_values)
            median_val = statistics.median(clean_values)
            std_val = statistics.stdev(clean_values) if len(clean_values) > 1 else None
        except Exception as e:
            logger.exception(f"Error calculating statistics: {e}")
            return {"mean": 0.0, "median": 0.0, "std": None}

        # Unrounded: these feed objectives such as cost_per_example_mean,
        # where 6-decimal rounding zeroed cheap per-call costs (#3220).
        # Rounding is a display concern.
        return {
            "mean": float(mean_val),
            "median": float(median_val),
            "std": std_val,
        }

    def aggregate_metrics(self) -> dict[str, Any]:
        """Aggregate all tracked metrics into summary statistics."""
        if not self.example_metrics:
            return self._empty_aggregated_metrics()

        # ``successful_metrics`` is used ONLY for the success-count/rate
        # summary fields below -- NOT for the token/response-time/cost value
        # lists. A trial where every example errored must still surface those
        # measurements (see the comment on `input_costs` below); an early
        # `if not successful_metrics: return empty` here would silently
        # re-drop the exact data #1964 fixed cost for, for every OTHER
        # metric, and for cost itself whenever a trial has zero successes.
        successful_metrics = [m for m in self.example_metrics if m.success]

        # Token, response-time, and cost stats are aggregated over every
        # example with a REAL measurement (`m.measured`, Traigent#2160 sol
        # re-review), NOT "successful examples only" (Traigent#1964) and NOT
        # "every example, period" (the #1964/#1965/#2111 round's own
        # over-correction). A provider call that ERRORED can still have
        # burned real, billable tokens and taken real wall-clock time before
        # failing (the LLM call itself succeeded and incurred cost/latency;
        # something downstream raised afterward) -- that example has
        # `measured=True` and MUST be included (this is what #1964 fixed).
        # But an example that errored BEFORE producing any output at all
        # (`LocalEvaluator._extract_llm_metrics_for_output`'s `output is
        # None` guard) never had anything extracted -- its zeros are the
        # ABSENCE of a measurement, not a measured zero, and it carries
        # `measured=False`. Blanket-including those rows (the #1964 round's
        # actual bug, caught by sol's third DO_NOT_MERGE) drags the reported
        # MEAN down for every trial with any never-measured example -- the
        # same defect class in the opposite direction, since zero is not
        # neutral in a mean. See `measured` on `ExampleMetrics` for the full
        # rationale and `test_aggregate_metrics_excludes_unmeasured_...` for
        # the negative-controlled regression test.
        measured_metrics = [m for m in self.example_metrics if m.measured]

        input_tokens = [m.tokens.input_tokens for m in measured_metrics]
        output_tokens = [m.tokens.output_tokens for m in measured_metrics]
        total_tokens = [m.tokens.total_tokens for m in measured_metrics]

        response_times = [m.response.response_time_ms for m in measured_metrics]

        # Cost statistics cover only examples whose cost was MEASURED; an
        # example with no captured usage has no cost, not a $0 cost (#2517).
        cost_measured_metrics = [m for m in measured_metrics if m.cost_measured]
        input_costs = [m.cost.input_cost for m in cost_measured_metrics]
        output_costs = [m.cost.output_cost for m in cost_measured_metrics]
        total_costs = [m.cost.total_cost for m in cost_measured_metrics]

        # Calculate statistics for each metric
        aggregated = {
            # Token metrics
            "input_tokens": self.calculate_statistics(input_tokens),
            "output_tokens": self.calculate_statistics(output_tokens),
            "total_tokens": self.calculate_statistics(total_tokens),
            # Response time metrics
            "response_time_ms": self.calculate_statistics(response_times),
            # Cost metrics
            "input_cost": self.calculate_statistics(input_costs),
            "output_cost": self.calculate_statistics(output_costs),
            "total_cost": self.calculate_statistics(total_costs),
            # Summary metrics
            "total_examples": len(self.example_metrics),
            "successful_examples": len(successful_metrics),
            "success_rate": (
                len(successful_metrics) / len(self.example_metrics)
                if len(self.example_metrics) > 0
                else 0.0
            ),
            "duration": self.get_duration(),
        }

        # Add tokens per second if available. Same measured-only scope as the
        # metrics above -- an errored-downstream example that WAS measured
        # can still report a real per-call token rate before it failed; an
        # unmeasured example never has one (`tokens_per_second` defaults to
        # `None`, so it is already naturally excluded, but the explicit
        # `m.measured` guard keeps this list's scope legible and immune to a
        # future change in that default).
        tps_values = [
            m.response.tokens_per_second
            for m in measured_metrics
            if m.response.tokens_per_second is not None
        ]
        if tps_values:
            aggregated["tokens_per_second"] = self.calculate_statistics(tps_values)

        return aggregated

    def _empty_aggregated_metrics(self) -> dict[str, Any]:
        """Return empty aggregated metrics structure."""
        # Check for strict metrics nulls mode
        strict_nulls = is_truthy(os.environ.get("TRAIGENT_STRICT_METRICS_NULLS"))
        missing_default = None if strict_nulls else 0.0

        empty_stats = {
            "mean": missing_default,
            "median": missing_default,
            # Sample std of zero values is undefined, never a fake 0.0 (#3226)
            "std": None,
        }
        return {
            "input_tokens": empty_stats.copy(),
            "output_tokens": empty_stats.copy(),
            "total_tokens": empty_stats.copy(),
            "response_time_ms": empty_stats.copy(),
            "input_cost": empty_stats.copy(),
            "output_cost": empty_stats.copy(),
            "total_cost": empty_stats.copy(),
            "total_examples": 0,
            "successful_examples": 0,
            "success_rate": missing_default,
            "duration": missing_default,
        }

    def _backend_accuracy(self) -> float | None:
        accuracy_value: float | None = None
        if self.example_metrics:
            accuracy_scores = self._accuracy_values_for_formatters()
            if accuracy_scores:
                accuracy_value = sum(accuracy_scores) / len(accuracy_scores)

        return accuracy_value

    def _backend_cost_values(
        self, aggregated: dict[str, Any], safe_get: Callable[..., float | None]
    ) -> tuple[
        float | None,
        list[ExampleMetrics],
        list[ExampleMetrics],
        float | None,
        float,
        float,
    ]:
        cost_per_example_mean = safe_get(aggregated, "total_cost", "mean")
        measured_metrics = [m for m in self.example_metrics if m.measured]
        cost_measured_metrics = [m for m in measured_metrics if m.cost_measured]
        cost_total: float | None
        if cost_measured_metrics:
            cost_total = sum(float(m.cost.total_cost) for m in cost_measured_metrics)
        elif self.example_metrics:
            # Rows exist but none carries a cost measurement (no captured
            # usage, or nothing was extracted at all): the trial's cost is
            # UNKNOWN. It is left out of the formatted metrics below
            # (``cost_unmeasured`` says why), never reported as 0.0 (#2517).
            cost_total = None
            cost_per_example_mean = None
        else:
            # Nothing measured -- either the tracker is empty, or every
            # tracked example errored before producing any output. Mirror
            # the mean's null/zero default so the strict-nulls contract
            # (None) and the normal contract (0.0) are preserved.
            cost_total = cost_per_example_mean

        # True when ANY measured example's cost could not be priced
        # (``ExampleMetrics.cost.unpriced``, #1597) -- the trial's ``cost``
        # total above is a real sum, but part of it may be an unknown-spend
        # $0 rather than verified-free $0. Threaded through so per-trial
        # consumers (trial summary table, ``result.trials[i]``, Pareto/
        # cost-objective logic) can tell the two apart instead of only
        # seeing a bare $0 (#1741, follow-up to #1597/#1407).
        # Wire-format ``MeasuresDict``/backend contract treats every measure
        # as numeric (bool is rejected for JSON Schema parity, see
        # ``traigent.cloud.dtos.MeasuresDict._validate_dict``) -- so this is
        # 1.0/0.0, never a Python ``bool``.
        cost_unpriced = 1.0 if any(m.cost.unpriced for m in measured_metrics) else 0.0
        # Explicit unknown-cost state counts even on an unmeasured row (e.g.
        # a live timed-out worker). A no-response failure with no such evidence
        # retains the existing measured-only statistics contract (#2160).
        cost_unmeasured = (
            1.0
            if (
                any(m.cost.unmeasured or m.cost.unpriced for m in self.example_metrics)
                or (self.example_metrics and not cost_measured_metrics)
                or self.unattributed_spend
            )
            else 0.0
        )
        if cost_unmeasured:
            # A partial sum (one measured-free row + one unknown row) is a
            # floor, not a total: claiming it as ``cost`` would let the trial
            # rank as cheaper than a fully measured one (#2517). It is
            # reported only as ``cost_lower_bound``.
            cost_total = None
            cost_per_example_mean = None
        return (
            cost_per_example_mean,
            measured_metrics,
            cost_measured_metrics,
            cost_total,
            cost_unpriced,
            cost_unmeasured,
        )

    @staticmethod
    def _backend_token_totals(
        measured_metrics: list[ExampleMetrics],
        aggregated: dict[str, Any],
        safe_get: Any,
    ) -> dict[str, float | None]:
        token_totals: dict[str, float | None]
        if measured_metrics:
            token_totals = {
                "input_tokens": float(
                    sum(m.tokens.input_tokens for m in measured_metrics)
                ),
                "output_tokens": float(
                    sum(m.tokens.output_tokens for m in measured_metrics)
                ),
                "total_tokens": float(
                    sum(m.tokens.total_tokens for m in measured_metrics)
                ),
            }
        else:
            # Nothing measured: mirror the mean's null/zero default.
            token_totals = {
                key: safe_get(aggregated, key, "mean")
                for key in ("input_tokens", "output_tokens", "total_tokens")
            }

        return token_totals

    def format_for_backend(
        self,
        extra_reserved: frozenset[str] = frozenset(),
        *,
        user_supplied_accuracy: bool = False,
    ) -> dict[str, Any]:
        """Format aggregated metrics for backend submission.

        ``extra_reserved`` carries the owning evaluator's runtime-only
        computable metric names (registered custom metrics + RAGAS names) so
        user-supplied tuple keys cannot overwrite an evaluator-computed value
        during the user-metric aggregation pass below.

        ``user_supplied_accuracy`` is accepted for compatibility and has no
        effect: accuracy provenance is per row (``accuracy_supplied`` /
        ``accuracy_builtin``) and read by ``_accuracy_values_for_formatters``.
        """
        try:
            aggregated = self.aggregate_metrics()
        except Exception as e:
            logger.exception(f"Error aggregating metrics: {e}")
            return self._empty_backend_format()

        strict_nulls = is_truthy(os.environ.get("TRAIGENT_STRICT_METRICS_NULLS"))

        # Safe getter with defaults
        def safe_get(
            d: dict[str, Any], key: str, subkey: str | None = None, default: float = 0.0
        ) -> float | None:
            """Safely get value from nested dict with default."""

            actual_default = None if strict_nulls else default

            try:
                if subkey:
                    return cast(
                        float | None, d.get(key, {}).get(subkey, actual_default)
                    )
                return cast(float | None, d.get(key, actual_default))
            except (AttributeError, TypeError):
                return actual_default

        # Format metrics in a cleaner format without _mean/_median/_std suffixes
        # Since measures now contain per-example data and summary_stats contain
        # the statistical aggregations, we only need the primary metrics here

        # Calculate accuracy from the shared formatter helper so this backend
        # payload and privacy summary_stats use the same denominator.
        # Unmeasured accuracy (no rows, no gold, built-in comparison skipped)
        # is None: never a success-derived 1.0 and never a default 0.0. A
        # measured zero stays 0.0.
        accuracy_value = MetricsTracker._backend_accuracy(self)

        duration_value = safe_get(aggregated, "duration")

        # ``cost`` MUST be the per-trial TOTAL (sum of per-example spend), NOT the
        # per-example mean (finding T2). The minimize-cost objective
        # (``orchestrator._extract_objective_values``), the results table, and the
        # portal all read this single ``cost`` key, yet the other two lanes emit a
        # TOTAL: the hybrid lane sets ``cost = total_cost`` (hybrid_api.py) and the
        # pruned lane sets ``cost`` to a cumulative partial sum
        # (trial_result_factory.py). Emitting the MEAN here made a completed trial
        # look ~N× cheaper than a pruned trial in the SAME run (biasing selection
        # and the "best cost") and ~N× cheaper than the hybrid lane for the same
        # config. Summing the per-example ``total_cost`` yields the same value the
        # authoritative ``total_cost`` is built from (see
        # ``orchestrator_helpers.extract_cost_from_results``), so per-config
        # ``cost`` now reconciles with ``total_cost`` instead of diverging by ~N.
        # The per-example mean is still useful and is preserved verbatim under the
        # distinct ``cost_per_example_mean`` key — ``cost`` is never overloaded.
        #
        # Summed over every MEASURED example (Traigent#2160 sol re-review),
        # not "successful examples only" (Traigent#1964) and not "every
        # tracked example, period" (the #1964 round's own over-correction --
        # see the `measured` field on `ExampleMetrics` and the comment on
        # `aggregate_metrics` above for the full rationale). A provider call
        # that ERRORED can still have burned real, billable tokens before
        # failing, and a trial where every single example errored may still
        # have spent real money -- silently reporting 0.0 cost for such a
        # trial would be a bigger, blunter version of the same under-count
        # #1964 closed for the mixed case. A SUM is numerically unaffected by
        # whether unmeasured (zero-default) rows are included -- they
        # contribute 0.0 either way -- but filtering keeps this scan
        # consistent with `aggregate_metrics`'s mean/median/std (which DOES
        # depend on the denominator) rather than silently disagreeing about
        # which examples "exist" in the trial.
        (
            cost_per_example_mean,
            measured_metrics,
            cost_measured_metrics,
            cost_total,
            cost_unpriced,
            cost_unmeasured,
        ) = MetricsTracker._backend_cost_values(self, aggregated, safe_get)

        # Known spend of a trial whose total is unknown or partial: what was
        # measured plus judge/evaluator spend on unmeasured examples. A floor,
        # never the cost.
        cost_lower_bound = sum(
            float(m.cost.total_cost) for m in cost_measured_metrics
        ) + sum(float(m.cost.known_cost) for m in self.example_metrics)
        cost_lower_bound += self.unattributed_known_cost
        # The priced part of an example that also had unpriced usage is spend.
        cost_lower_bound += sum(
            float(m.cost.total_cost)
            for m in measured_metrics
            if m.cost.unpriced and not m.cost.unmeasured
        )

        provider_billed_fraction = (
            sum(
                1
                for m in cost_measured_metrics
                if m.cost.cost_source == COST_SOURCE_PROVIDER_BILLED
            )
            / len(cost_measured_metrics)
            if cost_measured_metrics
            else None
        )

        # True when ANY measured example's token counts were fabricated from
        # character length (``LocalEvaluator._estimate_string_tokens``, #2263)
        # rather than captured from real usage. ``input_tokens``/
        # ``output_tokens``/``total_tokens`` below are totals over the SAME
        # measured rows, so this flag is the only signal that some of that
        # mean is a length-derived guess rather than measured usage --
        # without it a cost/token objective or the trial summary table
        # cannot tell "no LLM call was captured" from "a cheap one was".
        # Numeric (1.0/0.0), never a Python ``bool``: the wire-format
        # ``MeasuresDict`` rejects bool measures for JSON Schema parity
        # (``traigent.cloud.dtos.MeasuresDict``), same convention as
        # ``CostMetrics.unpriced``/``cost_unpriced`` (#1597/#1741).
        tokens_estimated = (
            1.0 if any(m.tokens.estimated for m in measured_metrics) else 0.0
        )

        token_totals = MetricsTracker._backend_token_totals(
            measured_metrics, aggregated, safe_get
        )

        formatted = {
            # Core metrics (single values)
            "score": accuracy_value,  # Use actual accuracy for score
            "accuracy": accuracy_value,  # Use actual accuracy
            "duration": duration_value,
            "execution_time_ms": (
                duration_value * 1000.0
                if isinstance(duration_value, (int, float))
                else duration_value
            ),
            # Per-trial TOTAL tokens over the same measured rows as ``cost``
            # (#1906): totals beside a cost total, never per-example means.
            # Per-example means remain in ``summary_stats``.
            "input_tokens": token_totals["input_tokens"],
            "output_tokens": token_totals["output_tokens"],
            "total_tokens": token_totals["total_tokens"],
            "response_time_ms": safe_get(aggregated, "response_time_ms", "mean"),
            # Per-trial TOTAL cost (consistent scale across all three lanes).
            "cost": cost_total,
            # Per-example MEAN cost, preserved under a distinct key.
            "cost_per_example_mean": cost_per_example_mean,
            # True iff any measured example's cost is unknown spend, not
            # verified-free $0 (#1741). See comment above.
            "cost_unpriced": cost_unpriced,
            # True iff any measured example has no cost measurement (#2517).
            "cost_unmeasured": cost_unmeasured,
            # Floor on the spend when the total is unknown/partial (#2517).
            "cost_lower_bound": (
                cost_lower_bound if cost_unmeasured and cost_lower_bound > 0 else None
            ),
            # Fraction (0.0-1.0) of cost-measured examples whose cost is the
            # provider's own billed charge (#2505). Numeric because measures
            # are numeric on the wire; the named per-trial source string is
            # ``cost_source_label``.
            "cost_provider_billed_fraction": provider_billed_fraction,
            # True iff any measured example's token counts are a length-derived
            # estimate, not captured usage (#2263). See comment above.
            "tokens_estimated": tokens_estimated,
            # Additional useful metrics
            "total_examples": aggregated["total_examples"],
            "successful_examples": aggregated["successful_examples"],
        }

        # Add tokens per second if available
        if "tokens_per_second" in aggregated:
            formatted["tokens_per_second"] = safe_get(
                aggregated, "tokens_per_second", "mean"
            )

        # Mean-aggregate user-supplied per-example custom metrics (e.g. the
        # composite_* telemetry keys from a (output, metrics_dict) return) the
        # same way accuracy aggregates above. These are rates/means/counts, so
        # mean across examples is the correct trial-level value. Standard keys
        # already produced above are excluded so we never double-count or
        # clobber the canonical aggregation.
        self._aggregate_user_custom_metrics(formatted, extra_reserved)

        return formatted

    def cost_source_label(self) -> str | None:
        """Per-trial cost source (#2505): one tag, ``"mixed"`` or ``None``.

        ``None`` when no example carries a cost measurement; ``"mixed"`` when
        measured examples disagree (an untagged example counts as unknown, so
        it also yields ``"mixed"`` beside a tagged one).
        """
        sources = {m.cost.cost_source for m in self.example_metrics if m.cost_measured}
        if not sources:
            return None
        if len(sources) == 1:
            return next(iter(sources))
        return COST_SOURCE_MIXED

    def _accuracy_values_for_formatters(self) -> list[float]:
        """Return the per-row accuracy values: the one contract for every view.

        The trial accuracy, ``format_for_backend`` and
        ``format_as_summary_stats`` all read this list, so they share one
        population and one mean. A row's value is, in order:

        1. a supplied accuracy (a metric function, or a returned mapping that
           sets ``accuracy``), regardless of gold and of success; it overrides
           exact match and the failed-attempt zero;
        2. otherwise, when built-in accuracy is configured and the row has
           gold: a failed new attempt is ``0.0``; a successful new row carries
           its exact-match ``1.0``/``0.0`` (``0.0`` for a missing output); a
           resumed row carries its stored numeric accuracy, or no value;
        3. otherwise no value (unmeasured; never derived from success, and no
           zero-fill for a row a metric function left without a value).
        """
        values: list[float] = []
        for metric in self.example_metrics:
            raw_accuracy = metric.custom_metrics.get("accuracy")
            if metric.accuracy_supplied and raw_accuracy is not None:
                values.append(float(raw_accuracy))
                continue
            if (
                metric.accuracy_builtin
                and metric.accuracy_unavailable
                and raw_accuracy is None
            ):
                # Declared built-in accuracy that could not be computed: the
                # row is unmeasured, not a miss (#2495).
                continue
            if (
                metric.accuracy_builtin
                and metric.accuracy_eligible
                and not metric.success
            ):
                # Declared built-in exact match: a failed eligible attempt is a
                # miss even when it retained a matching output or produced no
                # output at all.
                values.append(0.0)
                continue
            if metric.accuracy_builtin and not metric.accuracy_eligible:
                # Built-in exact match is not meaningful without gold.
                continue
            if raw_accuracy is not None:
                values.append(float(raw_accuracy))
            # Otherwise unmeasured: neither a hit nor a miss (#2495).
        return values

    def _aggregate_user_custom_metrics(
        self, formatted: dict[str, Any], extra_reserved: frozenset[str] = frozenset()
    ) -> None:
        """Mean-aggregate non-reserved custom metrics into ``formatted``.

        Delegates to the shared :func:`aggregate_user_custom_metrics` helper so
        the tuple-return metrics channel behaves identically on every public
        evaluator path: reserved evaluator-computed keys (the static
        :data:`RESERVED_METRIC_KEYS` plus the evaluator's runtime-only
        ``extra_reserved`` names) are skipped (never overwritten), already-present
        keys are left untouched, non-finite values are dropped, and the total key
        count is capped at :data:`TOTAL_MEASURES_CEILING` by truncating user keys
        only. Reserved-key skips here log at ``DEBUG``: this pass is fed the
        evaluator's own per-example ``custom_metrics`` (incl. injected cost/token
        keys), so a collision is evaluator-internal, not a user error.
        """
        if not self.example_metrics:
            return
        aggregate_user_custom_metrics(
            formatted,
            [
                row
                for m, row in zip(
                    self.example_metrics, self._custom_metric_rows(), strict=True
                )
                if m.success
            ],
            context="format_for_backend user metrics",
            extra_reserved=extra_reserved,
        )

    @property
    def sdk_evaluation_cost_only(self) -> bool:
        """Whether evaluation_cost, if present, has no user producer."""
        return not any(
            "evaluation_cost" in m.custom_metrics and not m.sdk_evaluation_cost
            for m in self.example_metrics
        )

    def _custom_metric_rows(self) -> list[dict[str, Any]]:
        """Never average SDK judge costs into a user metric of the same name."""
        if self.sdk_evaluation_cost_only:
            return [m.custom_metrics for m in self.example_metrics]
        return [
            {k: v for k, v in m.custom_metrics.items() if k != "evaluation_cost"}
            if m.sdk_evaluation_cost
            else m.custom_metrics
            for m in self.example_metrics
        ]

    def _empty_backend_format(self) -> dict[str, Any]:
        """Return empty backend format structure when error occurs."""
        # Check for strict metrics nulls mode
        strict_nulls = is_truthy(os.environ.get("TRAIGENT_STRICT_METRICS_NULLS"))
        missing_default = None if strict_nulls else 0.0

        return {
            # Accuracy was never measured on this path: always unmeasured.
            "score": None,
            "accuracy": None,
            "duration": missing_default,
            "input_tokens": missing_default,
            "output_tokens": missing_default,
            "total_tokens": missing_default,
            "response_time_ms": missing_default,
            "cost": missing_default,
            "total_examples": 0,
            "successful_examples": 0,
        }

    def format_as_summary_stats(
        self, *, user_supplied_accuracy: bool = False
    ) -> dict[str, Any]:
        """Format metrics as pandas.describe()-compatible summary statistics.

        This format is used for privacy-preserving mode where individual
        results are not transmitted, only aggregated statistics.

        Token/cost/response-time stats are computed over every MEASURED
        example (``m.measured``, Traigent#2160 sol re-review), not just
        ``m.success`` ones (Traigent#1964 sibling path found during the
        #1963/#1964/#1965/#2111 pre-merge review) and not "every example,
        period" (that round's own over-correction). An example whose
        provider call ERRORED can still have burned real, billable tokens
        before failing downstream (output parsing, a scoring function, the
        eval harness) -- ``LocalEvaluator._extract_llm_metrics_for_output``
        extracts those token/cost/response-time figures from the output
        BEFORE ``example_metric.success`` is set from the error, so they are
        already genuinely recorded (``measured=True``) on such an
        ``ExampleMetrics``; filtering to ``m.success`` dropped them,
        understating summary-stats cost/token totals the exact same way the
        three sites fixed in ``format_for_backend``/``aggregate_metrics``/
        ``BaseEvaluator._compute_cost`` were understating theirs. But an
        example with NO real measurement at all (the decorated function
        raised before producing any output -- the ``output is None`` guard
        in ``_extract_llm_metrics_for_output``) carries ``measured=False``:
        its zeros are the ABSENCE of a measurement, not a measured zero, and
        including them is NOT harmless -- zero is not neutral in a mean, so
        blanket-including every example (the bug this fix now closes)
        silently dragged the reported mean down for any trial with an
        unmeasured example. See ``ExampleMetrics.measured`` for the full
        rationale.

        Returns:
            Dictionary with summary_stats structure matching pandas.describe()
        """
        if not self.example_metrics:
            return self._empty_summary_stats()

        all_metrics = self.example_metrics
        measured_metrics = [m for m in all_metrics if m.measured]

        # Accuracy uses the same provenance-aware denominator as
        # ``format_for_backend``. It intentionally remains independent of
        # ``measured``: missing cost/token telemetry does not erase an
        # execution attempt from an accuracy objective.
        accuracy_values = self._accuracy_values_for_formatters()

        metrics_data = self._built_in_metric_values(accuracy_values, measured_metrics)
        # These built-in keys must always appear in the output (with a
        # zero-count describe structure if nothing was measured) even when
        # every tracked example is `measured=False` -- callers rely on their
        # presence. Captured BEFORE the optional tokens_per_second/custom-
        # metric keys below, which keep their existing "only if present"
        # semantics.
        always_emit_keys = set(metrics_data)

        # Add tokens per second if available
        tps_values = [
            m.response.tokens_per_second
            for m in measured_metrics
            if m.response.tokens_per_second is not None
        ]
        if tps_values:
            metrics_data["tokens_per_second"] = tps_values

        # Add any other custom metrics that appear in all examples
        self._add_custom_summary_values(metrics_data)

        # Generate pandas.describe()-compatible statistics for each metric.
        # Built-in keys (`always_emit_keys`) are always emitted, even with an
        # empty `values` list (e.g. every tracked example was
        # `measured=False`) -- `_calculate_describe_stats([])` already
        # returns a proper zero-count structure. Optional/custom-metric keys
        # keep the pre-existing "only if non-empty" behavior.
        # describe() dicts plus scalar flags/None placeholders (#2517)
        summary_metrics: dict[str, Any] = {}
        for metric_name, values in metrics_data.items():
            if values or metric_name in always_emit_keys:
                summary_metrics[metric_name] = self._calculate_describe_stats(values)

        # Build the complete summary_stats structure
        summary_stats = {
            "metrics": summary_metrics,
            "execution_time": self.get_duration(),
            "total_examples": len(self.example_metrics),
            "metadata": {
                "sdk_version": get_version(),
                "aggregation_method": "pandas.describe",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        }

        self._apply_summary_cost_completeness(
            summary_metrics, all_metrics, measured_metrics
        )

        return summary_stats

    @staticmethod
    def _built_in_metric_values(
        accuracy_values: list[float], measured_metrics: list[ExampleMetrics]
    ) -> dict[str, list[int | float]]:
        return {
            "accuracy": accuracy_values,
            "input_tokens": [m.tokens.input_tokens for m in measured_metrics],
            "output_tokens": [m.tokens.output_tokens for m in measured_metrics],
            "total_tokens": [m.tokens.total_tokens for m in measured_metrics],
            "response_time_ms": [m.response.response_time_ms for m in measured_metrics],
            "input_cost": [
                m.cost.input_cost for m in measured_metrics if m.cost_measured
            ],
            "output_cost": [
                m.cost.output_cost for m in measured_metrics if m.cost_measured
            ],
            "total_cost": [
                m.cost.total_cost for m in measured_metrics if m.cost_measured
            ],
        }

    def _add_custom_summary_values(
        self, metrics_data: dict[str, list[int | float]]
    ) -> None:
        """Add per-row values for custom metrics not already in ``metrics_data``."""
        if not self.example_metrics:
            return
        # Find common custom metrics across all examples
        all_custom_keys: set[str] = set()
        custom_rows = self._custom_metric_rows()
        user_evaluation_cost = not self.sdk_evaluation_cost_only
        for row in custom_rows:
            all_custom_keys.update(row.keys())

        # Add custom metrics that we haven't already handled
        for key in all_custom_keys:
            # Skip accuracy as we've already handled it
            if key in metrics_data or key == "accuracy":
                continue
            custom_values = self._custom_values_for_key(
                key, custom_rows, user_evaluation_cost, self.example_metrics
            )
            if custom_values:
                metrics_data[key] = custom_values

    @staticmethod
    def _custom_values_for_key(
        key: str,
        custom_rows: list[dict[str, Any]],
        user_evaluation_cost: bool,
        example_metrics: Sequence[ExampleMetrics] = (),
    ) -> list[Any]:
        custom_values: list[Any] = []
        for index, row in enumerate(custom_rows):
            if key in row:
                custom_values.append(row[key])
            elif key == "evaluation_cost" and user_evaluation_cost:
                # An excluded SDK entry is not a user measurement
                # of zero. Use the same samples as the scalar mean.
                continue
            elif index < len(example_metrics) and (
                key in example_metrics[index].unmeasured_custom_keys
            ):
                # The metric function returned NaN/inf for this example: it is
                # unmeasured, not a measured zero (Traigent#2950).
                continue
            else:
                custom_values.append(0.0)  # Default value if metric not present
        return custom_values

    def _apply_summary_cost_completeness(
        self,
        summary_metrics: dict[str, Any],
        all_metrics: list[ExampleMetrics],
        measured_metrics: list[ExampleMetrics],
    ) -> None:
        """Flag incomplete cost aggregates inside ``summary_metrics`` (#2517).

        ``total_cost`` etc. are describe() over the examples that HAD a cost
        measurement; an example with none contributes nothing, so a zero-count
        (or partial) describe is not a $0 trial. Say so with the same
        flag/floor vocabulary the per-trial formatter uses, so the submission
        path can send the flag (and the reported lower bound) instead of the
        placeholder zero means.
        """
        cost_measured_metrics = [m for m in measured_metrics if m.cost_measured]
        if not cost_measured_metrics:
            # No cost sample at all: describe([]) would post zero means for a
            # cost nobody measured. The schema allows null here (#2517).
            for cost_key in _COST_DESCRIBE_KEYS:
                if cost_key in summary_metrics:
                    summary_metrics[cost_key] = None
        if not (
            any(m.cost.unmeasured or m.cost.unpriced for m in all_metrics)
            or not cost_measured_metrics
            or self.unattributed_spend
        ):
            return
        # Scalars inside ``metrics``: the summary_stats schema allows a
        # number next to the describe() dicts, but no extra top-level keys.
        summary_metrics["cost_unmeasured"] = 1.0
        lower_bound = (
            sum(float(m.cost.total_cost) for m in cost_measured_metrics)
            + sum(float(m.cost.known_cost) for m in all_metrics)
            + self.unattributed_known_cost
            + sum(
                float(m.cost.total_cost)
                for m in measured_metrics
                if m.cost.unpriced and not m.cost.unmeasured
            )
        )
        if lower_bound > 0:
            summary_metrics["cost_lower_bound"] = lower_bound

    def _empty_summary_stats(self) -> dict[str, Any]:
        """Return empty summary stats structure."""
        empty_describe = {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "25%": 0.0,
            "50%": 0.0,
            "75%": 0.0,
            "max": 0.0,
        }

        return {
            "metrics": {
                "accuracy": empty_describe.copy(),
                "input_tokens": empty_describe.copy(),
                "output_tokens": empty_describe.copy(),
                "total_tokens": empty_describe.copy(),
                "response_time_ms": empty_describe.copy(),
                # Nothing ran: no cost sample exists, so no zero mean (#2517).
                "total_cost": None,
            },
            "execution_time": 0.0,
            "total_examples": 0,
            "metadata": {
                "sdk_version": get_version(),
                "aggregation_method": "pandas.describe",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        }

    def _calculate_describe_stats(
        self, values: Sequence[int | float]
    ) -> dict[str, float | None]:
        """Calculate pandas.describe()-compatible statistics.

        Returns statistics in the exact format of pandas.DataFrame.describe():
        count, mean, std, min, 25%, 50%, 75%, max

        pandas reports NaN for every statistic of zero values and for the
        sample ``std`` of one value; we report ``None`` for those (#3226).
        """
        # NaN/inf are not measurements; statistics.stdev would also raise on them.
        values = [v for v in values if math.isfinite(v)]
        if not values:
            return {
                "count": 0,
                "mean": None,
                "std": None,
                "min": None,
                "25%": None,
                "50%": None,
                "75%": None,
                "max": None,
            }

        sorted_values = sorted(values)
        n = len(values)

        # Calculate percentiles
        def percentile(data, p):
            """Calculate percentile using linear interpolation (same as pandas)."""
            if not data:
                return 0.0
            try:
                k = (len(data) - 1) * p
                f = int(k)
                c = k - f
                if f + 1 < len(data):
                    return float(data[f] * (1 - c) + data[f + 1] * c)
                return float(data[f])
            except (IndexError, TypeError, ValueError) as e:
                logger.warning(f"Error calculating percentile: {e}")
                return 0.0

        return {
            "count": n,
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if n > 1 else None,
            "min": min(values),
            "25%": percentile(sorted_values, 0.25),
            "50%": percentile(sorted_values, 0.50),  # median
            "75%": percentile(sorted_values, 0.75),
            "max": max(values),
        }


# Response Handler Hierarchy


def _valid_provider_usage_cost(usage_cost: Any) -> bool:
    return (
        isinstance(usage_cost, (int, float))
        and not isinstance(usage_cost, bool)
        and math.isfinite(usage_cost)
        and usage_cost >= 0
    )


def _populate_generic_cost(response: Any, cost_metrics: CostMetrics) -> None:
    if isinstance(response.cost, dict):
        cost_metrics.input_cost = response.cost.get("input", 0.0)
        cost_metrics.output_cost = response.cost.get("output", 0.0)
        cost_metrics.total_cost = response.cost.get("total", 0.0)
    else:
        cost_metrics.total_cost = float(response.cost)


def _populate_hidden_cost(hidden_params: Any, cost_metrics: CostMetrics) -> bool:
    response_cost = (
        hidden_params.get("response_cost")
        if hasattr(hidden_params, "get")
        else getattr(hidden_params, "response_cost", None)
    )
    if isinstance(response_cost, (int, float)) and response_cost > 0:
        cost_metrics.total_cost = float(response_cost)
        cost_metrics.cost_estimated = True
        cost_metrics.cost_source = COST_SOURCE_TABLE
        logger.debug(
            "Extracted cost $%.6f from _hidden_params.response_cost "
            "(LiteLLM fallback estimate, no explicit provider charge found).",
            cost_metrics.total_cost,
        )
        return True
    return False


def _warn_invalid_usage_cost(usage_cost: Any) -> None:
    if usage_cost is not None:
        # Say it out loud: the figure the provider sent was
        # unusable, so what lands on the trial is an ESTIMATE.
        # Cost accounting fails closed — an invalid charge becomes
        # unknown spend, never a silent $0 and never the bad value.
        logger.warning(
            "Ignoring unusable provider-reported usage.cost %r "
            "(must be a finite, non-negative, non-boolean "
            "number). The cost recorded for this call is a "
            "price-table ESTIMATE, not the provider's charge.",
            usage_cost,
        )


class ResponseHandler(ABC):
    """Base class for handling different LLM provider response formats."""

    def __init__(self, next_handler: Optional["ResponseHandler"] = None) -> None:
        self._next_handler = next_handler

    @abstractmethod
    def can_handle(self, response: Any) -> bool:
        """Check if this handler can process the response."""
        pass

    @abstractmethod
    def extract_tokens(self, response: Any) -> TokenMetrics:
        """Extract token metrics from response."""
        pass

    @abstractmethod
    def extract_response_time(self, response: Any) -> float:
        """Extract response time in milliseconds."""
        pass

    def extract_metadata_cost(self, response: Any) -> CostMetrics:
        """Extract cost information from response metadata if available.

        Checks the following sources in order, preferring an explicit
        provider-reported charge — including an explicit ``$0`` — over a
        LiteLLM/local price-table estimate (#2274):
        1. ``response.cost`` — generic cost attribute (dict or scalar). Used
           only when it parses to a POSITIVE amount. A bare ``.cost`` on an
           arbitrary response object is far more often an uninitialised
           placeholder than a provider charge, so a ``0.0`` here must not
           short-circuit the authoritative source below (#2342).
        2. ``response.usage.cost`` — LiteLLM's Usage object exposes ``cost``
           when the provider (e.g. OpenRouter) includes it in the usage
           block. litellm's own ``Usage`` does not define ``cost``, so the
           attribute's mere presence means the provider supplied it: this is
           the authoritative figure, retained even when it is exactly ``0.0``
           and flagged via ``CostMetrics.cost_explicit`` so the downstream
           cost path keeps it instead of substituting a price-table estimate.
           Accepted only when finite, non-negative and not a ``bool``; an
           unusable value is logged and falls back to the estimate below — it
           is never recorded, and never silently treated as ``$0``.
        3. ``response._hidden_params['response_cost']`` — LiteLLM sets this
           for OpenRouter and other providers. On some routes LiteLLM copies
           the provider's own charge here; on others it is a local
           price-table estimate. Used only as a fallback when no explicit
           charge was found above, and flagged via
           ``CostMetrics.cost_estimated`` since its provenance is unknown.
        """
        cost_metrics = CostMetrics()

        # 1. Generic ``response.cost`` attribute (dict or scalar). Only a
        #    POSITIVE value short-circuits. Returning as soon as a cost was
        #    *parsed* — including a parsed 0.0 — let a placeholder
        #    ``response.cost = 0`` shadow BOTH the authoritative ``usage.cost``
        #    below and the LiteLLM figure after it, so a response carrying
        #    ``cost = 0`` next to a real ``usage.cost = 0.0042`` was priced
        #    from the offline table instead: a 9x UNDER-report of real spend,
        #    and 1282x for ``usage.cost = 0.25`` (#2342). Returning a zero
        #    here never preserved anything in the first place — the generic
        #    path does not set ``cost_explicit``, so ``handle``'s
        #    ``total_cost > 0 or cost_explicit`` test discarded it one frame
        #    up regardless.
        if hasattr(response, "cost"):
            try:
                _populate_generic_cost(response, cost_metrics)
            except (TypeError, ValueError) as e:
                logger.debug(f"Failed to parse cost from response: {e}")

        if cost_metrics.total_cost > 0.0:
            cost_metrics.cost_source = COST_SOURCE_SELF_REPORTED
            return cost_metrics

        # 2. LiteLLM Usage.cost field — an explicit provider-reported charge.
        #    Checked before the hidden-params estimate below, and an explicit
        #    0.0 is retained rather than treated as "no cost found" (#2274).
        usage = getattr(response, "usage", None)
        if usage is not None:
            try:
                usage_cost = getattr(usage, "cost", None)
                # Validate the AUTHORITATIVE figure before trusting it, since
                # dropping the old ``> 0`` filter also dropped every sanity
                # check it incidentally performed (#2342):
                #  * ``bool`` is a subclass of ``int``, so ``isinstance(True,
                #    int)`` is True and ``float(True)`` is 1.0 — a stray
                #    boolean would book a $1.00 charge;
                #  * a negative reached ``format_for_backend`` verbatim
                #    (``usage.cost = -1`` produced ``cost: -1.0``), because the
                #    explicit-$0 bypass downstream tests ``<= 0.0`` and so also
                #    skipped the plausibility reconciler;
                #  * ``inf`` reached the ledger as ``inf``, and ``NaN`` set
                #    ``cost_explicit`` on a value that then lost to the
                #    estimate anyway — a provenance flag that lied.
                # A rejected value is NOT a $0 charge: fall through to the
                # estimate and say so in the log.
                if _valid_provider_usage_cost(usage_cost):
                    cost_metrics.total_cost = float(cast(float, usage_cost))
                    # litellm's own ``Usage`` object does NOT define ``cost``
                    # (verified: ``hasattr(Usage(...), "cost") is False``), so
                    # the attribute exists only because the provider supplied
                    # it. An explicit 0.0 here therefore means "the provider
                    # charged nothing", not "no cost was reported", and must
                    # survive to the ledger instead of being overwritten by a
                    # price-table guess (#2274).
                    cost_metrics.cost_explicit = True
                    cost_metrics.cost_source = COST_SOURCE_PROVIDER_BILLED
                    logger.debug(
                        "Extracted cost $%.6f from usage.cost "
                        "(explicit provider-reported cost).",
                        cost_metrics.total_cost,
                    )
                    return cost_metrics
                _warn_invalid_usage_cost(usage_cost)
            except Exception as e:  # pragma: no cover
                logger.debug(f"Failed to parse cost from usage.cost: {e}")

        # 3. LiteLLM hidden params — used only as a fallback estimate when no
        #    explicit charge was reported above; flagged as such (#2274).
        hidden_params = getattr(response, "_hidden_params", None)
        if hidden_params is not None:
            try:
                if _populate_hidden_cost(hidden_params, cost_metrics):
                    return cost_metrics
            except Exception as e:  # pragma: no cover
                logger.debug(f"Failed to parse cost from _hidden_params: {e}")

        return cost_metrics

    def extract_metadata_info(self, response: Any, metrics: ExampleMetrics) -> None:
        """Extract additional metrics from metadata."""
        if not hasattr(response, "metadata") or not isinstance(response.metadata, dict):
            return

        metadata = response.metadata

        # Extract token information
        if "tokens" in metadata and isinstance(metadata["tokens"], dict):
            tokens = metadata["tokens"]
            metrics.tokens.input_tokens = tokens.get(
                "input", metrics.tokens.input_tokens
            )
            metrics.tokens.output_tokens = tokens.get(
                "output", metrics.tokens.output_tokens
            )
            metrics.tokens.total_tokens = (
                metrics.tokens.input_tokens + metrics.tokens.output_tokens
            )

        # Extract cost information
        if "cost" in metadata:
            cost = metadata["cost"]
            if isinstance(cost, dict):
                metrics.cost.input_cost = cost.get("input", metrics.cost.input_cost)
                metrics.cost.output_cost = cost.get("output", metrics.cost.output_cost)
                metrics.cost.total_cost = cost.get("total", metrics.cost.total_cost)
            else:
                try:
                    metrics.cost.total_cost = float(cost)
                except (TypeError, ValueError):
                    pass
            metrics.cost.cost_source = COST_SOURCE_SELF_REPORTED

        # Extract response time
        if "response_time_ms" in metadata:
            try:
                metrics.response.response_time_ms = float(metadata["response_time_ms"])
            except (TypeError, ValueError):
                pass

    @classmethod
    def _extract_cache_counts(cls, response: Any) -> tuple[int | None, int | None]:
        """Cached/total input tokens from the response usage; unknown -> Nones."""
        from traigent.core.cache_usage import cache_counts_from_usage

        usage = cls._safe_getattr(response, "usage")
        if usage is None and isinstance(response, dict):
            usage = response.get("usage")
        try:
            return cache_counts_from_usage(usage)
        except Exception:  # noqa: BLE001 - never fail metrics on cache parsing
            return None, None

    @staticmethod
    def _safe_getattr(obj: Any, name: str) -> Any:
        try:
            return getattr(obj, name, None)
        except Exception:
            return None

    def _extract_choices_finish_reason(self, response: Any) -> str | None:
        """Check OpenAI/LiteLLM-style ``choices[0].finish_reason`` (object or dict).

        Covers OpenAI, Azure OpenAI, and OpenAI-compatible endpoints
        (OpenRouter, Gemini-via-LiteLLM).
        """
        choices = self._safe_getattr(response, "choices")
        if choices is None and isinstance(response, dict):
            choices = response.get("choices")
        if not choices:
            return None

        try:
            choice = choices[0]
        except Exception:
            choice = None
        if choice is None:
            return None

        reason = self._safe_getattr(choice, "finish_reason")
        if reason is None and isinstance(choice, dict):
            reason = choice.get("finish_reason")
        return str(reason) if reason else None

    def _extract_toplevel_finish_reason(self, response: Any) -> str | None:
        """Check a top-level ``finish_reason``/``stop_reason`` attribute or dict key.

        Covers Anthropic's ``stop_reason`` and dict responses.
        """
        for attr in ("finish_reason", "stop_reason"):
            reason = self._safe_getattr(response, attr)
            if reason:
                return str(reason)
            if isinstance(response, dict):
                reason = response.get(attr)
                if reason:
                    return str(reason)
        return None

    def _extract_metadata_finish_reason(self, response: Any) -> str | None:
        """Check a ``metadata``/``response_metadata`` dict's finish/stop reason.

        Covers LangChain responses and the internal response-wrapper metadata
        in ``integrations/utils/response_wrapper.py``.
        """
        for meta_attr in ("metadata", "response_metadata"):
            metadata_dict = self._safe_getattr(response, meta_attr)
            # Fall back to the mapping lookup when the response IS a dict, the
            # way the other two branches already do. Without it a dict-shaped
            # response carrying its reason under ``metadata`` reported "no
            # signal" -- including the internal wrapper shape this docstring
            # names. Splitting the three branches apart is what made the
            # inconsistency visible: two handled dicts, this one did not.
            if metadata_dict is None and isinstance(response, dict):
                metadata_dict = response.get(meta_attr)
            if isinstance(metadata_dict, dict):
                for key in ("finish_reason", "stop_reason"):
                    reason = metadata_dict.get(key)
                    if reason:
                        return str(reason)
        return None

    def extract_finish_reason(self, response: Any) -> str | None:
        """Extract a provider finish/stop reason from ``response`` (issue #1809).

        Generic across providers so no subclass needs to override it. Tries
        each provider-shape lookup below in order and returns the first hit;
        see each helper's docstring for the provider shapes it covers.

        Returns ``None`` when no provider signal is available -- never
        fabricated, so an unrecognized response shape reports "no signal",
        not a false "not truncated". Every attribute access is guarded: a
        response object (real SDK object, ``unittest.mock.Mock``, or a test
        double with a raising property) must never turn this best-effort
        extraction into a hard failure of the whole metrics pipeline.
        """
        for lookup in (
            self._extract_choices_finish_reason,
            self._extract_toplevel_finish_reason,
            self._extract_metadata_finish_reason,
        ):
            reason = lookup(response)
            if reason:
                return reason
        return None

    def handle(self, response: Any) -> ExampleMetrics | None:
        """Handle the response or pass to next handler."""
        if self.can_handle(response):
            metrics = ExampleMetrics()
            metrics.tokens = self.extract_tokens(response)
            (
                metrics.cache_read_tokens,
                metrics.cache_total_input_tokens,
            ) = self._extract_cache_counts(response)
            metrics.response.response_time_ms = self.extract_response_time(response)

            # Extract cost from response if available
            response_cost = self.extract_metadata_cost(response)
            # ``or cost_explicit`` is load-bearing: without it an explicit
            # provider-reported $0 was dropped here and ``metrics.cost`` kept
            # its zero-valued default, which ``_calculate_cost_for_metrics``
            # then read as "no cost found" and replaced with a price-table
            # estimate (#2274).
            if response_cost.total_cost > 0 or response_cost.cost_explicit:
                metrics.cost = response_cost

            # Extract additional metadata
            self.extract_metadata_info(response, metrics)

            # Extract finish/stop reason for the truncation guard (#1809).
            metrics.finish_reason = self.extract_finish_reason(response)

            return metrics
        elif self._next_handler:
            return self._next_handler.handle(response)
        else:
            return None


class OpenAIResponseHandler(ResponseHandler):
    """Handler for OpenAI ChatCompletion responses."""

    def can_handle(self, response: Any) -> bool:
        # More specific check for OpenAI - look for prompt_tokens and completion_tokens
        if not hasattr(response, "usage"):
            return False
        usage = response.usage
        return hasattr(usage, "prompt_tokens") and hasattr(usage, "completion_tokens")

    def extract_tokens(self, response: Any) -> TokenMetrics:
        if not hasattr(response, "usage"):
            return TokenMetrics()
        usage = response.usage
        return _checked_tokens(
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            getattr(usage, "total_tokens", None),
        )

    def extract_response_time(self, response: Any) -> float:
        recorded = recorded_response_time_ms(response)
        if recorded is not None:
            return recorded
        if hasattr(response, "response_time_ms") and isinstance(
            response.response_time_ms, (int, float)
        ):
            return float(response.response_time_ms)
        elif hasattr(response, "_response_time"):
            return cast(float, response._response_time)
        return 0.0


class AnthropicResponseHandler(ResponseHandler):
    """Handler for Anthropic API responses."""

    @staticmethod
    def _has_usage_attr(usage: Any, name: str) -> bool:
        if isinstance(usage, dict):
            return name in usage
        return hasattr(usage, name)

    def _is_anthropic_message(self, response: Any) -> bool:
        """Check for explicit Anthropic Message class with claude model."""
        if type(response).__name__ != "Message" or not hasattr(response, "content"):
            return False
        return (
            hasattr(response, "model")
            and "claude" in str(getattr(response, "model", "")).lower()
        )

    def _has_anthropic_usage_pattern(self, response: Any) -> bool:
        """Check for Anthropic-specific usage token keys (not OpenAI)."""
        if not hasattr(response, "usage"):
            return False
        usage = response.usage
        _has = self._has_usage_attr
        has_anthropic_tokens = (
            (_has(usage, "input_tokens") and _has(usage, "output_tokens"))
            or (_has(usage, "num_input_tokens") and _has(usage, "num_output_tokens"))
            or (_has(usage, "inputTokens") and _has(usage, "outputTokens"))
        )
        has_openai_tokens = _has(usage, "prompt_tokens") and _has(
            usage, "completion_tokens"
        )
        return has_anthropic_tokens and not has_openai_tokens

    def _is_claude_model_without_choices(self, response: Any) -> bool:
        """Check for model name containing claude without OpenAI choices attr."""
        if not hasattr(response, "model"):
            return False
        if "claude" not in str(getattr(response, "model", "")).lower():
            return False
        return not hasattr(response, "choices")

    def can_handle(self, response: Any) -> bool:
        # Check for Anthropic-specific attributes via three strategies
        return (
            self._is_anthropic_message(response)
            or self._has_anthropic_usage_pattern(response)
            or self._is_claude_model_without_choices(response)
        )

    def extract_tokens(self, response: Any) -> TokenMetrics:
        tokens = TokenMetrics()
        if hasattr(response, "usage"):
            usage = response.usage

            # Support both object-style and dict-style usage
            def _get(u: Any, name: str) -> Any:
                if isinstance(u, dict):
                    return u.get(name)
                return getattr(u, name, None)

            def _first_reported(*names: str) -> Any:
                # First key that is present and not None. Plain ``or``
                # chaining would skip falsy invalid values such as ``False``
                # and silently treat them as unreported (Traigent#3252).
                for name in names:
                    value = _get(usage, name)
                    if value is not None:
                        return value
                return None

            input_val = _first_reported(
                "input_tokens", "num_input_tokens", "inputTokens", "prompt_tokens"
            )
            output_val = _first_reported(
                "output_tokens",
                "num_output_tokens",
                "outputTokens",
                "completion_tokens",
            )
            total_val = _get(usage, "total_tokens")

            return _checked_tokens(input_val, output_val, total_val)
        return tokens

    def extract_response_time(self, response: Any) -> float:
        if hasattr(response, "response_time_ms") and isinstance(
            response.response_time_ms, (int, float)
        ):
            return float(response.response_time_ms)
        elif hasattr(response, "latency") and isinstance(
            response.latency, (int, float)
        ):
            return float(response.latency) * 1000  # Convert to ms
        return 0.0


class LangChainResponseHandler(ResponseHandler):
    """Handler for LangChain response objects."""

    def can_handle(self, response: Any) -> bool:
        # Check for LangChain-specific patterns
        return (
            hasattr(response, "llm_output")
            or hasattr(response, "generations")
            or hasattr(response, "usage_metadata")  # LangChain AIMessage
            or hasattr(response, "response_metadata")  # LangChain ChatOpenAI responses
            or str(type(response).__module__).startswith("langchain")
        )

    @staticmethod
    def _tokens_from_usage(
        usage: Any, input_keys: tuple[str, ...], output_keys: tuple[str, ...]
    ) -> TokenMetrics:
        """Validate one LangChain usage mapping; invalid counts mean unknown."""

        def _first(keys: tuple[str, ...]) -> Any:
            for key in keys:
                if key in usage:
                    return usage[key]
            return None

        return _checked_tokens(
            _first(input_keys), _first(output_keys), usage.get("total_tokens")
        )

    @staticmethod
    def _extract_response_metadata_tokens(metadata: Any, tokens: TokenMetrics) -> bool:
        # token_usage (ChatOpenAI format) then usage (alternative format).
        for usage_field, in_keys, out_keys in (
            ("token_usage", ("prompt_tokens",), ("completion_tokens",)),
            (
                "usage",
                ("input_tokens", "prompt_tokens"),
                ("output_tokens", "completion_tokens"),
            ),
        ):
            if usage_field in metadata and isinstance(metadata[usage_field], dict):
                found = LangChainResponseHandler._tokens_from_usage(
                    metadata[usage_field], in_keys, out_keys
                )
                tokens.input_tokens = found.input_tokens
                tokens.output_tokens = found.output_tokens
                tokens.total_tokens = found.total_tokens
                tokens.invalid = found.invalid
                if found.invalid or tokens.total_tokens > 0:
                    # Invalid counts end the search: never fall through to a
                    # different usage field and price that as measured.
                    return True
        return False

    def extract_tokens(self, response: Any) -> TokenMetrics:
        tokens = TokenMetrics()

        # Check usage_metadata for token usage (langchain_core AIMessage)
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            tokens = self._tokens_from_usage(
                response.usage_metadata, ("input_tokens",), ("output_tokens",)
            )
            if tokens.invalid or tokens.total_tokens > 0:
                return tokens

        # Check response_metadata for token usage (alternative format)
        if hasattr(response, "response_metadata") and response.response_metadata:
            metadata = response.response_metadata

            if LangChainResponseHandler._extract_response_metadata_tokens(
                metadata, tokens
            ):
                return tokens

        # Check llm_output for token usage (older format)
        if hasattr(response, "llm_output") and isinstance(response.llm_output, dict):
            llm_output = response.llm_output
            # A null or non-mapping ``token_usage`` is unmeasured, not an error (#3148).
            if isinstance(llm_output.get("token_usage"), dict):
                tokens = self._tokens_from_usage(
                    llm_output["token_usage"],
                    ("prompt_tokens",),
                    ("completion_tokens",),
                )

        return tokens

    def extract_response_time(self, response: Any) -> float:
        # First check response_metadata for injected timing
        if hasattr(response, "response_metadata") and isinstance(
            response.response_metadata, dict
        ):
            if "response_time_ms" in response.response_metadata:
                try:
                    return float(response.response_metadata["response_time_ms"])
                except (TypeError, ValueError):
                    pass

        # Fall back to direct attribute
        if hasattr(response, "response_time_ms"):
            return float(response.response_time_ms)

        return 0.0


class DictResponseHandler(ResponseHandler):
    """Handler for dictionary responses with token counts."""

    def can_handle(self, response: Any) -> bool:
        if not isinstance(response, dict):
            return False
        # Check if it has token-related keys
        return any(
            key in response
            for key in ["input_tokens", "output_tokens", "total_tokens", "usage"]
        )

    def extract_tokens(self, response: Any) -> TokenMetrics:
        """Extract tokens from dict response."""
        if not isinstance(response, dict):
            return TokenMetrics()

        # Direct token fields
        input_raw = response.get("input_tokens")
        output_raw = response.get("output_tokens")
        total_raw = response.get("total_tokens")

        # Check for usage field (OpenAI style)
        if "usage" in response and isinstance(response["usage"], dict):
            usage = response["usage"]
            input_raw = usage.get("prompt_tokens", usage.get("input_tokens", input_raw))
            output_raw = usage.get(
                "completion_tokens", usage.get("output_tokens", output_raw)
            )
            total_raw = usage.get("total_tokens", total_raw)

        return _checked_tokens(input_raw, output_raw, total_raw)

    def extract_response_time(self, response: Any) -> float:
        """Extract response time from dict."""
        if not isinstance(response, dict):
            return 0.0
        # Check common keys for response time
        for key in ["response_time_ms", "response_time", "latency", "duration"]:
            if key in response:
                value = response[key]
                if isinstance(value, (int, float)):
                    # Convert to ms if needed
                    if key == "latency" or key == "duration":
                        return float(value * 1000)
                    return float(value)
        return 0.0


class GenericResponseHandler(ResponseHandler):
    """Fallback handler for any response format."""

    def can_handle(self, response: Any) -> bool:
        return True  # Always can handle as fallback

    def extract_tokens(self, response: Any) -> TokenMetrics:
        metadata = getattr(response, "metadata", None)
        if isinstance(metadata, dict):
            usage = metadata.get("usage") or metadata.get("token_usage")
            if isinstance(usage, dict):
                return _checked_tokens(
                    usage.get("input_tokens", usage.get("prompt_tokens")),
                    usage.get("output_tokens", usage.get("completion_tokens")),
                    usage.get("total_tokens"),
                )
        return TokenMetrics()  # Return empty metrics

    def extract_response_time(self, response: Any) -> float:
        recorded = recorded_response_time_ms(response)
        if recorded is not None:
            return recorded
        # Try common response time attributes
        for attr in ["response_time_ms", "latency", "_response_time"]:
            if hasattr(response, attr):
                value = getattr(response, attr)
                if isinstance(value, (int, float)):
                    return float(value * 1000 if attr == "latency" else value)
        return 0.0


class ResponseHandlerFactory:
    """Factory for creating response handler chains."""

    @staticmethod
    def create_handler_chain() -> ResponseHandler:
        """Create a chain of response handlers in order of specificity."""
        generic = GenericResponseHandler()
        dict_handler = DictResponseHandler(generic)
        langchain = LangChainResponseHandler(dict_handler)
        anthropic = AnthropicResponseHandler(langchain)
        openai = OpenAIResponseHandler(anthropic)
        return openai


def _infer_model_name_from_response(response: Any) -> str | None:
    """Infer a model name from an LLM response when the config supplies none.

    Multi-model/multi-step agents often have no single ``model`` key in the
    optimization config, so the central cost-calculation chokepoint must be
    able to recover the model from the response itself (the SDK-side
    equivalent of ``LocalEvaluator._infer_model_name_from_output`` /
    ``CustomEvaluatorWrapper``'s response fallback, but shared by every path
    that funnels through ``extract_llm_metrics``, e.g. #1599).

    Must never raise: a response whose ``model``/``response_metadata``/
    ``llm_output`` accessor is a property that raises on access would
    otherwise propagate out of ``extract_llm_metrics`` and abort cost
    calculation entirely, instead of the intended "skip cost, log a
    warning" degradation.
    """
    from traigent.utils.response_model import infer_response_model

    return infer_response_model(response)


def _calculate_cost_for_metrics(
    metrics: ExampleMetrics,
    model_name: str | None,
    original_prompt: Any,
    response_text: str | None,
    prompt_length: int | None = None,
    response_length: int | None = None,
) -> None:
    """Calculate and update cost metrics.

    Uses cost_from_tokens() as the canonical cost path when token counts are
    available, falling back to deprecated text-based functions otherwise.
    """
    if metrics.tokens.estimated:
        # Traigent#2263: character-length-derived counts (``LocalEvaluator.
        # _estimate_string_tokens``) are a guess, not a measurement -- there
        # is no real spend behind them to price. In the current call graph
        # this function always runs BEFORE the estimate is written, so this
        # is currently a no-op guard; it exists so a future reordering (or a
        # new caller) cannot silently start pricing fabricated tokens as if
        # they were real usage.
        return

    from traigent.utils.env_config import is_strict_cost_accounting

    strict_cost_accounting = is_strict_cost_accounting()
    # NOTE: ``TRAIGENT_MOCK_LLM`` no longer suppresses cost calculation here
    # (S2-B retirement of the mock flag). Cost is always computed from the
    # real token counts so that production traces reflect real spend even if
    # a stale env var leaks into a deployed environment. ``TRAIGENT_GENERATE_MOCKS``
    # is preserved because it is an internal fixture-recording knob, not a
    # user-facing mock-LLM toggle.
    generate_mocks_env = os.environ.get("TRAIGENT_GENERATE_MOCKS", "").lower()

    if generate_mocks_env == "true":
        _handle_mock_mode(metrics, prompt_length, response_length)
        return

    if metrics.cost.cost_explicit and metrics.cost.total_cost <= 0.0:
        # The provider explicitly reported a $0 charge (e.g. a free-tier
        # OpenRouter route). Return before BOTH the price-table path below and
        # ``_reconcile_reported_cost_with_tokens``: that reconciler clamps any
        # reported total sitting below
        # ``REPORTED_COST_PLAUSIBILITY_FLOOR_RATIO`` of the token-derived
        # estimate, which for $0 is every priced model -- so routing an
        # explicit $0 through it would restore the very overwrite this fixes
        # (#2274). ``unpriced`` stays False on purpose: this is verified free,
        # not unknown spend.
        logger.debug(
            "Keeping explicit provider-reported $0 cost for model %r "
            "(tokens: in=%d, out=%d); price-table estimate suppressed.",
            model_name,
            metrics.tokens.input_tokens,
            metrics.tokens.output_tokens,
        )
        return

    if metrics.cost.total_cost > 0.0:
        _reconcile_reported_cost_with_tokens(metrics, model_name)
        return

    if not model_name:
        _skip_cost_for_unnamed_model(metrics, strict_cost_accounting)
        return

    _price_call_and_check_zero_cost(
        metrics, model_name, original_prompt, response_text, strict_cost_accounting
    )


def _skip_cost_for_unnamed_model(
    metrics: ExampleMetrics, strict_cost_accounting: bool
) -> None:
    """Fail (strict, tokens captured) or warn when no model name can price a call."""
    # Tokens were captured, so there WAS spend: recording $0 here is the
    # same "unpriced call scores free" defect as an unknown model, and
    # under strict accounting it must fail instead. A response with no
    # tokens at all is a different case (nothing to price) and stays a
    # warning in both modes.
    if strict_cost_accounting and (
        metrics.tokens.input_tokens > 0 or metrics.tokens.output_tokens > 0
    ):
        from traigent.utils.cost_calculator import UnknownModelError

        raise UnknownModelError(
            "Cost accounting is strict for this run and tokens were "
            f"captured (in={metrics.tokens.input_tokens}, "
            f"out={metrics.tokens.output_tokens}) but no model name was "
            "available to price them, so the call is not recorded as $0. "
            "Fix by choosing one of: 1) expose the model name on the LLM "
            "response (a 'model' or 'model_name' attribute or key, or "
            "LangChain response_metadata/llm_output), 2) include a "
            "'model' key in the optimization configuration, 3) set "
            "TRAIGENT_STRICT_COST_ACCOUNTING=false to accept $0 for "
            "calls that cannot be priced."
        )
    # No tokens were captured: a model-free objective (plain function, cached
    # lookup, deterministic scorer). Nothing was spent, the example is marked
    # cost-unmeasured by the caller, and the per-trial and run-level warnings
    # already carry the actionable text, so a per-example WARNING is only
    # noise that scales with trials x examples (Traigent#3235). Captured
    # tokens with no model name stay a WARNING: that is real, unpriced spend.
    input_tokens = metrics.tokens.input_tokens
    output_tokens = metrics.tokens.output_tokens
    log_skip = logger.warning if input_tokens > 0 or output_tokens > 0 else logger.debug
    log_skip(
        "Cost calculation skipped: model_name is None/empty. "
        "Ensure the optimization config includes a 'model' key or "
        "the LLM response exposes the model name. "
        "tokens=(in=%d, out=%d)",
        input_tokens,
        output_tokens,
    )


def _price_call_and_check_zero_cost(
    metrics: ExampleMetrics,
    model_name: str,
    original_prompt: Any,
    response_text: str | None,
    strict_cost_accounting: bool,
) -> None:
    """Price one call; warn on a suspicious zero cost, log and maybe re-raise errors."""
    try:
        _compute_cost(
            metrics,
            model_name,
            original_prompt,
            response_text,
            strict_cost_accounting=strict_cost_accounting,
        )

        # Log when cost ends up at zero despite having tokens — this is the
        # most actionable diagnostic for the "$0 cost" issue (#325).
        if math.isclose(metrics.cost.total_cost, 0.0, abs_tol=1e-12) and (
            metrics.tokens.input_tokens > 0 or metrics.tokens.output_tokens > 0
        ):
            logger.warning(
                "Cost is $0.00 despite non-zero tokens for model %r "
                "(in=%d, out=%d). Model may be missing from pricing tables.",
                model_name,
                metrics.tokens.input_tokens,
                metrics.tokens.output_tokens,
            )
    except Exception as e:
        logger.exception(
            "Cost calculation failed for model %s: %s (tokens: in=%d, out=%d)",
            model_name,
            e,
            metrics.tokens.input_tokens,
            metrics.tokens.output_tokens,
        )
        if (
            strict_cost_accounting
            or os.environ.get("TRAIGENT_DEBUG", "").lower() == "true"
        ):
            raise


def _token_derived_cost(
    metrics: ExampleMetrics, model_name: str | None
) -> tuple[float, float, float] | None:
    """Token-derived estimate ``(input, output, total)``, or ``None``."""
    result = _token_derived_estimate(metrics, model_name)
    return None if result is None else result[:3]


def _token_derived_estimate(
    metrics: ExampleMetrics, model_name: str | None
) -> tuple[float, float, float, bool] | None:
    if not model_name:
        return None
    in_tokens = metrics.tokens.input_tokens
    out_tokens = metrics.tokens.output_tokens
    if in_tokens <= 0 and out_tokens <= 0:
        return None

    try:
        input_cost, output_cost, upper_bound = _price_with_cached_input(
            metrics, model_name, False
        )
    except Exception:  # pragma: no cover - defensive; never break the trial
        logger.debug(
            "Cost breakdown backfill failed for model %r", model_name, exc_info=True
        )
        return None

    derived_total = input_cost + output_cost
    if derived_total <= 0.0:
        return None
    return input_cost, output_cost, derived_total, upper_bound


def _reconcile_reported_cost_with_tokens(
    metrics: ExampleMetrics, model_name: str | None
) -> None:
    """Backfill plausible reported costs and clamp implausible under-reports.

    Provider-reported and user-injected cost paths set ``total_cost`` directly
    and often leave the per-trial breakdown at 0.0. When real token counts and
    known model pricing are available, derive a canonical token-cost estimate.
    Reported costs remain authoritative unless they are implausibly below that
    estimate. If token data or pricing is unavailable, this is the residual BYOK
    trust boundary: accept the caller/provider-reported value as-is.
    """
    derived = _token_derived_estimate(metrics, model_name)
    if derived is None:
        return

    input_cost, output_cost, derived_total, upper_bound = derived
    authoritative_total = metrics.cost.total_cost
    # The provider's own billed charge is not a self-report: it may sit well
    # below a stale table price (OpenRouter routing to a cheaper upstream), and
    # the floor would replace the real bill with the table figure (#2505). Only
    # the exact ``provider_billed`` tag skips the floor; anything else,
    # including an unknown source, keeps it.
    provider_billed = metrics.cost.cost_source == COST_SOURCE_PROVIDER_BILLED
    # An estimate that priced cached tokens at the full rate (no cached rate in
    # the table) is an UPPER bound, so it cannot prove a lower reported cost
    # implausible. A LOWER bound (cache reads free, fresh input and output at
    # table rates) still can: a reported cost below it is an under-report
    # whatever the unknown cached rate is (Traigent#3253).
    if upper_bound:
        lower = _cached_read_free_lower_bound(metrics, model_name)
        if lower is None:
            _backfill_cost_breakdown(metrics, input_cost, output_cost, derived_total)
            return
        input_cost, output_cost = lower
        derived_total = input_cost + output_cost
    if (
        not provider_billed
        and authoritative_total < derived_total * REPORTED_COST_PLAUSIBILITY_FLOOR_RATIO
    ):
        logger.warning(
            "Reported LLM cost $%.8f for model %r is implausibly below token-derived "
            "estimate $%.8f (tokens: in=%d, out=%d); using token-derived cost "
            "for runtime enforcement.",
            authoritative_total,
            model_name,
            derived_total,
            metrics.tokens.input_tokens,
            metrics.tokens.output_tokens,
        )
        metrics.cost.input_cost = input_cost
        metrics.cost.output_cost = output_cost
        metrics.cost.total_cost = derived_total
        metrics.cost.cost_source = COST_SOURCE_TABLE
        if upper_bound:
            # Clamped to a lower bound only: the true bill may be higher.
            metrics.cost.cache_rate_unknown = True
        return

    if upper_bound:
        # Reported cost sits between the bounds: accept it, scale the split
        # against the full-rate (upper) estimate as before.
        derived = _token_derived_estimate(metrics, model_name)
        if derived is not None:
            input_cost, output_cost, derived_total, _ = derived
    _backfill_cost_breakdown(metrics, input_cost, output_cost, derived_total)


def _cached_read_free_lower_bound(
    metrics: ExampleMetrics, model_name: str | None
) -> tuple[float, float] | None:
    """``(input, output)`` cost with cache-read tokens priced at 0, or ``None``."""
    if not model_name:
        return None
    from traigent.utils import cost_calculator

    cached = metrics.cache_read_tokens or 0
    in_tokens = metrics.tokens.input_tokens
    if cached <= 0 or cached > in_tokens:
        return None
    try:
        fresh, output = cost_calculator.cost_from_tokens(
            in_tokens - cached,
            metrics.tokens.output_tokens,
            model_name,
            strict=False,
        )
    except Exception:  # pragma: no cover - defensive; never break the trial
        return None
    if fresh + output <= 0.0:
        return None
    return fresh, output


def _backfill_cost_breakdown(
    metrics: ExampleMetrics,
    input_cost: float,
    output_cost: float,
    derived_total: float,
) -> None:
    """Populate input_cost/output_cost when only total_cost is known (#1423)."""
    if metrics.cost.input_cost > 0.0 or metrics.cost.output_cost > 0.0:
        return

    authoritative_total = metrics.cost.total_cost
    # Scale the derived split to match the authoritative total so the two stay
    # consistent (provider-reported totals can differ slightly from token math).
    scale = authoritative_total / derived_total
    metrics.cost.input_cost = input_cost * scale
    metrics.cost.output_cost = output_cost * scale
    metrics.cost.total_cost = authoritative_total
    logger.debug(
        "Backfilled cost breakdown: in=$%.6f out=$%.6f (total=$%.6f)",
        metrics.cost.input_cost,
        metrics.cost.output_cost,
        metrics.cost.total_cost,
    )


def _handle_mock_mode(
    metrics: ExampleMetrics,
    prompt_length: int | None,
    response_length: int | None,
) -> None:
    """Set zero costs in mock mode, estimating tokens from text length."""
    if prompt_length is not None and metrics.tokens.input_tokens == 0:
        metrics.tokens.input_tokens = max(1, prompt_length // 4)
    if response_length is not None and metrics.tokens.output_tokens == 0:
        metrics.tokens.output_tokens = max(1, response_length // 4)
    if metrics.tokens.input_tokens > 0 or metrics.tokens.output_tokens > 0:
        metrics.tokens.total_tokens = (
            metrics.tokens.input_tokens + metrics.tokens.output_tokens
        )
    metrics.cost.input_cost = 0.0
    metrics.cost.output_cost = 0.0
    metrics.cost.total_cost = 0.0


def _cost_with_cached_input(
    metrics: ExampleMetrics, model_name: str, strict: bool
) -> tuple[float, float]:
    """Recorded cost: :func:`_price_with_cached_input`, flagging an unknown rate."""
    input_cost, output_cost, rate_unknown = _price_with_cached_input(
        metrics, model_name, strict
    )
    if rate_unknown:
        metrics.cost.cache_rate_unknown = True
        logger.warning(
            "No usable cached-input rate for model %r; %d cached prompt "
            "tokens priced at the full input rate (cost is an upper bound).",
            model_name,
            metrics.cache_read_tokens,
        )
    return input_cost, output_cost


def _price_with_cached_input(
    metrics: ExampleMetrics, model_name: str, strict: bool
) -> tuple[float, float, bool]:
    """``cost_from_tokens`` with cache-read input priced at the cached rate.

    Applies only when the response's input count INCLUDES the cache reads
    (OpenAI / Gemini shape: ``cache_total_input_tokens == input_tokens``).
    Disjoint shapes (Bedrock / Anthropic) and unknown cache counts are left on
    the existing path. When the table has no cached rate (or one above the
    fresh rate) the full input rate is kept and the third element is True:
    the figure may overstate but never undercounts (Traigent#3253).
    Returns ``(input_cost, output_cost, cache_rate_unknown)``; pure, no flags.
    """
    from traigent.utils import cost_calculator

    in_tokens = metrics.tokens.input_tokens
    out_tokens = metrics.tokens.output_tokens
    cached = metrics.cache_read_tokens
    full = cost_calculator.cost_from_tokens(
        in_tokens, out_tokens, model_name, strict=strict
    )
    if (
        not cached
        or cached <= 0
        or cached > in_tokens
        or metrics.cache_total_input_tokens != in_tokens
    ):
        return full[0], full[1], False

    rate = cost_calculator.get_cached_input_rate(model_name)
    fresh_rate = full[0] / in_tokens if in_tokens > 0 else 0.0
    if rate is None or rate > fresh_rate or fresh_rate <= 0.0:
        return full[0], full[1], fresh_rate > 0.0
    fresh_cost, output_cost = cost_calculator.cost_from_tokens(
        in_tokens - cached, out_tokens, model_name, strict=strict
    )
    return fresh_cost + cached * rate, output_cost, False


def _compute_cost(
    metrics: ExampleMetrics,
    model_name: str,
    original_prompt: Any,
    response_text: str | None,
    *,
    strict_cost_accounting: bool,
) -> None:
    """Compute cost using cost_from_tokens (preferred) or legacy text path."""
    # Ensure total tokens computed
    if metrics.tokens.total_tokens == 0:
        metrics.tokens.total_tokens = (
            metrics.tokens.input_tokens + metrics.tokens.output_tokens
        )

    if metrics.tokens.input_tokens > 0 or metrics.tokens.output_tokens > 0:
        # Preferred path: use canonical cost_from_tokens directly
        input_cost, output_cost = _cost_with_cached_input(
            metrics, model_name, strict_cost_accounting
        )
        metrics.cost.input_cost = input_cost
        metrics.cost.output_cost = output_cost
        metrics.cost.total_cost = input_cost + output_cost
        metrics.cost.cost_source = COST_SOURCE_TABLE
        if metrics.cost.total_cost > 0:
            logger.debug(
                "Cost calculated for %s: $%.6f via cost_from_tokens",
                model_name,
                metrics.cost.total_cost,
            )
        else:
            # Non-strict path: the model priced to $0 despite non-zero tokens
            # (litellm + custom + built-in tables all miss). Record it so the
            # optimizer can surface a result-level warning to the USER instead
            # of leaving only a buried log (#1407). Strict accounting never
            # reaches here — ``cost_from_tokens(strict=True)`` raises above.
            from traigent.utils.cost_calculator import record_unpriced_runtime_model

            record_unpriced_runtime_model(model_name)
            # Mark this example's cost as "unknown", not "verified free", so
            # trial/result-level aggregation (#1597) does not silently treat
            # the unpriced usage as zero-cost when reporting total spend.
            metrics.cost.unpriced = True
    else:
        logger.debug(
            "No token usage extracted for model %s; "
            "falling back to deprecated text-based cost calculation",
            model_name,
        )
        # Legacy fallback: text-based cost (deprecated)
        _try_legacy_cost_calculation(
            metrics,
            model_name,
            original_prompt,
            response_text,
        )


def _try_legacy_cost_calculation(
    metrics: ExampleMetrics,
    model_name: str,
    original_prompt: Any,
    response_text: str | None,
) -> None:
    """Legacy cost calculation using deprecated text-based functions."""
    backward_compatible = False

    if calculate_prompt_cost is not None and original_prompt is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            metrics.cost.input_cost = calculate_prompt_cost(original_prompt, model_name)
        backward_compatible = True

    if calculate_completion_cost is not None and response_text is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            metrics.cost.output_cost = calculate_completion_cost(
                response_text, model_name
            )
        backward_compatible = True

    if backward_compatible:
        metrics.cost.total_cost = metrics.cost.input_cost + metrics.cost.output_cost


class CostCalculator:
    """Backward-compat shim — delegates to module-level functions.

    .. deprecated::
        Use ``_calculate_cost_for_metrics()`` or ``cost_from_tokens()`` directly.
    """

    def __init__(self) -> None:
        self.logger = logger

    def calculate_cost(
        self,
        metrics: ExampleMetrics,
        model_name: str | None,
        original_prompt: Any,
        response_text: str | None,
        prompt_length: int | None = None,
        response_length: int | None = None,
    ) -> None:
        _calculate_cost_for_metrics(
            metrics,
            model_name,
            original_prompt,
            response_text,
            prompt_length=prompt_length,
            response_length=response_length,
        )

    def _try_unified_cost_calculation(
        self,
        metrics: ExampleMetrics,
        model_name: str,
        original_prompt: Any,
        response_text: str | None,
        prompt_length: int | None = None,
        response_length: int | None = None,
    ) -> None:
        del prompt_length, response_length
        from traigent.utils.env_config import is_strict_cost_accounting

        _compute_cost(
            metrics,
            model_name,
            original_prompt,
            response_text,
            strict_cost_accounting=is_strict_cost_accounting(),
        )


class MetricsCalculator:
    """Helper for calculating derived metrics."""

    @staticmethod
    def calculate_tokens_per_second(metrics: ExampleMetrics) -> None:
        """Calculate and set tokens per second if possible."""
        try:
            if (
                isinstance(metrics.tokens.total_tokens, (int, float))
                and isinstance(metrics.response.response_time_ms, (int, float))
                and metrics.tokens.total_tokens > 0
                and metrics.response.response_time_ms
                > 0.001  # Minimum 1 microsecond to avoid division by zero
            ):
                metrics.response.tokens_per_second = metrics.tokens.total_tokens / (
                    metrics.response.response_time_ms / 1000
                )
        except (TypeError, ValueError, AttributeError) as e:
            logger.debug(f"Failed to calculate tokens per second: {e}")


def _is_in_response_billing_provider(response: Any) -> bool:
    """True when the response comes from a provider that bills in-response.

    Currently only OpenRouter (``usage.cost``). Identified by LiteLLM's
    ``custom_llm_provider`` hidden param, an ``openrouter/`` model prefix, or
    OpenRouter's own top-level ``provider`` field. Anything else, or any
    lookup failure, is False (fail closed).
    """
    try:
        hidden = getattr(response, "_hidden_params", None)
        if isinstance(hidden, dict):
            if str(hidden.get("custom_llm_provider", "")).lower() == "openrouter":
                return True
        model = getattr(response, "model", None)
        if isinstance(model, str) and model.lower().startswith("openrouter/"):
            return True
        provider = getattr(response, "provider", None)
        return isinstance(provider, str) and bool(provider)
    except Exception:
        return False


def extract_llm_metrics(
    response: Any,
    model_name: str | None = None,
    original_prompt: Any | None = None,
    response_text: str | None = None,
    prompt_length: int | None = None,
    response_length: int | None = None,
    response_captured: bool = False,
    estimate_from_text: bool = True,
) -> ExampleMetrics:
    """Extract metrics from LLM response objects with cost calculation.

    This function uses a handler pattern to extract metrics from various LLM response formats:
    - OpenAI ChatCompletion responses
    - Anthropic responses
    - LangChain responses
    - Custom response formats

    Args:
        response: The response object from an LLM call
        model_name: The model name used for the LLM call (for cost calculation)
        original_prompt: The original prompt sent to the LLM (for accurate cost calculation)
        response_text: The response text from the LLM (for accurate cost calculation)
        prompt_length: Length of prompt in privacy mode (alternative to original_prompt)
        response_length: Length of response in privacy mode (alternative to response_text)
        response_captured: True only when ``response`` is a response the SDK
            itself captured from a provider call. A caller-supplied object
            (e.g. a returned ``raw_response``) is never provider-billed: any
            cost it carries is a self-report (#2505). Defaults to False
            (fail closed).
        estimate_from_text: When False, a response that carries no usable usage
            and no billing evidence is left unmeasured instead of being priced
            from ``original_prompt`` / ``response_text`` length (Traigent#3251).
            Unlike ``response_captured`` this grants no billing trust.

    Returns:
        ExampleMetrics with extracted token, cost, and response metrics
    """
    # Create handler chain and extract basic metrics
    handler_chain = ResponseHandlerFactory.create_handler_chain()
    metrics = handler_chain.handle(response)
    if (
        metrics is not None
        and metrics.cost.cost_source == COST_SOURCE_PROVIDER_BILLED
        and not (response_captured and _is_in_response_billing_provider(response))
    ):
        # Fail closed (#2505): only an SDK-captured response from a provider
        # known to bill inside the response keeps the floor exemption.
        metrics.cost.cost_source = COST_SOURCE_SELF_REPORTED
        # An explicit $0 skips pricing only for a trusted provider-billed
        # response; an untrusted zero is priced/floored like any under-report.
        metrics.cost.cost_explicit = False

    if metrics is None:
        # No handler extracted anything real for this response -- mark it
        # unmeasured so aggregation excludes its placeholder zeros from
        # mean/median/std cost, token, and response-time statistics (see
        # `ExampleMetrics.measured`). In practice unreachable while
        # `GenericResponseHandler` (always `can_handle() -> True`) terminates
        # the chain, but kept fail-safe rather than fail-silent.
        metrics = ExampleMetrics(measured=False)
        logger.warning("No handler could process the response, using empty metrics")

    # Record whether this response carried a real measurement, BEFORE any
    # downstream estimation (``LocalEvaluator._estimate_string_tokens`` fills
    # token counts from character counts for plain-string outputs, which is
    # indistinguishable from a measurement once it lands on the trial). A run
    # that never gets here with real usage has an UNMEASURED cost column, not
    # a cheap one.
    usage_captured = (
        metrics.tokens.input_tokens > 0
        or metrics.tokens.output_tokens > 0
        or metrics.cost.total_cost > 0
    )
    if usage_captured:
        from traigent.utils.cost_calculator import record_captured_usage

        record_captured_usage()

    # Calculate cost using canonical cost_from_tokens path. Fall back to the
    # model name carried on the response itself when the config supplies none
    # (multi-model/multi-step agents have no single config 'model' key; #1599).
    effective_model_name = model_name or _infer_model_name_from_response(response)
    no_billing_evidence = not (
        metrics.cost.total_cost > 0 or metrics.cost.cost_explicit
    )
    if metrics.tokens.invalid and no_billing_evidence:
        # The provider reported an unusable token count (Traigent#3252): usage
        # is unknown, so do not estimate a cost from text either. The example
        # falls through to the ``cost.unmeasured`` guard below.
        logger.warning(
            "Provider token usage was invalid for model %r; "
            "cost is unmeasured, not priced",
            effective_model_name,
        )
    elif not estimate_from_text and not usage_captured and no_billing_evidence:
        # A captured provider response that carried no usable usage (missing
        # usage, or null token counts; Traigent#3251). The call happened and
        # its spend is unknown. A length-based estimate from the
        # prompt/answer text would be recorded as a measurement with 0 tokens,
        # so none is made; the ``cost.unmeasured`` guard below flags it.
        logger.warning(
            "Response for model %r carried no usable usage; "
            "cost is unmeasured, not estimated from text",
            effective_model_name,
        )
    else:
        _calculate_cost_for_metrics(
            metrics,
            effective_model_name,
            original_prompt,
            response_text,
            prompt_length=prompt_length,
            response_length=response_length,
        )

    # Nothing was captured and the length-based (privacy-mode) path priced
    # nothing either: the cost is UNKNOWN, not $0 (Traigent#2517). The global
    # mock flag is not evidence that THIS call was simulated (a raw client can
    # still execute), so it grants no exemption; a simulated call carries usage
    # from the mock interceptor and is measured through ``usage_captured``.
    if (
        not usage_captured
        and metrics.measured
        and metrics.cost.total_cost <= 0
        and not metrics.cost.cost_explicit
    ):
        metrics.cost.unmeasured = True

    # Calculate derived metrics
    MetricsCalculator.calculate_tokens_per_second(metrics)

    return metrics
