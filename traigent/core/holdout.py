"""A locked final test (holdout): reserve it, keep it out, score it once.

``reserve_holdout`` splits a dataset into a search side and a holdout side.
``optimize()`` refuses held-out rows before any agent call. ``score_holdout``
evaluates only the selected winner (and optionally one baseline) on the holdout,
once, through the same fixed-configuration path as ``compare()``; the opening is
recorded locally first (see :mod:`traigent.core.holdout_record`).

The reservation that lets ``optimize()`` recognize a holdout row by content lives
in this process only. The record of openings survives restarts.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import math
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, cast

from traigent.core.holdout_record import claim_opening
from traigent.evaluators.base import Dataset, EvaluationExample
from traigent.identity.content_identity import compute_public_input_digest
from traigent.tvl.models import PromotionPolicy
from traigent.tvl.promotion_gate import ObjectiveSpec, PromotionGate
from traigent.utils.deterministic_indices import deterministic_index_order
from traigent.utils.example_manifest import (
    SPLIT_TEST,
    contains_held_out,
    declare_split,
    mark_derived,
)
from traigent.utils.exceptions import HoldoutEvaluationError, HoldoutLeakageError

if TYPE_CHECKING:
    from traigent.api.types import OptimizationResult
    from traigent.core.optimized_function import OptimizedFunction

#: Aggregate metrics a score reports besides the objectives and metric functions.
_USAGE_METRICS = (
    "cost",
    "total_cost",
    "latency",
    "response_time_ms",
    "input_tokens",
    "output_tokens",
    "total_tokens",
)
_MAX_POSITIONS_SHOWN = 10

_reserved_inputs: set[str] = set()
_reserved_lock = threading.Lock()


_scoring: ContextVar[bool] = ContextVar("traigent_holdout_scoring", default=False)
_log_guard_installed = False


def _install_log_guard() -> None:
    """Withhold the text of the SDK's own log records made while scoring.

    Evaluators name rows by the caller's ids and quote agent errors, which may
    quote the row. The whole message is replaced, never scrubbed.
    """
    global _log_guard_installed
    with _reserved_lock:
        if _log_guard_installed:
            return
        create = logging.getLogRecordFactory()

        def guarded(*args: Any, **kwargs: Any) -> logging.LogRecord:
            record = create(*args, **kwargs)
            if _scoring.get() and record.name.split(".")[0] == "traigent":
                record.msg = "Scoring a holdout: message withheld."
                record.args = ()
                record.exc_info = record.exc_text = record.stack_info = None
            return record

        logging.setLogRecordFactory(guarded)
        _log_guard_installed = True


def subset_dataset(
    dataset: Dataset, indices: Sequence[int], name: str, split: str
) -> Dataset:
    """The rows of ``dataset`` at ``indices``, declared to be ``split``."""
    subset = Dataset(
        examples=[dataset.examples[i] for i in indices],
        name=name,
        description=dataset.description,
        metadata=dict(dataset.metadata or {}),
    )
    mark_derived(subset, dataset, indices)
    declare_split(subset, split)
    return subset


def _input_digest(example: EvaluationExample) -> str | None:
    """Content digest of a row's input, or ``None`` when it has no canonical form."""
    try:
        return str(compute_public_input_digest(example.input_data))
    except Exception:  # callers decide what an undigestible row means
        return None


def _required_digests(dataset: Dataset) -> list[str]:
    digests = []
    for position, example in enumerate(dataset.examples):
        digest = _input_digest(example)
        if digest is None:
            raise ValueError(  # no-echo-ok: a row position
                f"The input of row {position} cannot be digested (not plain JSON "
                "data), so it cannot be kept out of optimization."
            )
        digests.append(digest)
    return digests


def _holdout_digest(input_digests: Sequence[str]) -> str:
    """Order-independent digest of a holdout's inputs (labels do not change it)."""
    joined = "\n".join(sorted(input_digests)).encode("ascii")
    return "holdout-v1:" + hashlib.sha256(joined).hexdigest()


def _reserve_inputs(input_digests: Sequence[str]) -> None:
    with _reserved_lock:
        _reserved_inputs.update(input_digests)


def refuse_held_out(dataset: Dataset, *, declared_split_allowed: bool = False) -> None:
    """Raise when ``dataset`` holds rows that must not be optimized on.

    ``declared_split_allowed`` is for the skill trainer's rollouts over its own
    splits. It never allows a row reserved with ``reserve_holdout``.
    """
    if not declared_split_allowed and contains_held_out(dataset):
        raise HoldoutLeakageError(
            "This dataset holds held-out test rows, so it cannot be optimized "
            "on. Optimize on the search side and score the holdout with "
            "traigent.score_holdout()."
        )
    with _reserved_lock:
        if not _reserved_inputs:
            return
        reserved = set(_reserved_inputs)
    positions = [
        position
        for position, example in enumerate(dataset.examples)
        if _input_digest(example) in reserved
    ]
    if positions:
        raise HoldoutLeakageError(  # no-echo-ok: row count and positions
            f"{len(positions)} row(s) of this dataset repeat the input of a "
            f"reserved holdout row (positions {positions[:_MAX_POSITIONS_SHOWN]}). "
            "Use the search side here and score the holdout with "
            "traigent.score_holdout()."
        )


def _refuse_searched(
    func: OptimizedFunction,
    result: OptimizationResult,
    input_digests: Sequence[str],
) -> None:
    """Raise when a holdout input is among the rows ``result`` was searched on.

    These are the rows of every ``optimize()`` run of ``func`` in this process.
    For a result whose run is not among them, the declared dataset too.
    """
    rows = list(func._searched_rows.values())
    if (
        result.optimization_id not in func._searched_result_ids
        and func.eval_dataset is not None
    ):
        rows += func._dataset_from_source(func.eval_dataset).examples
    searched = {_input_digest(example) for example in rows}
    positions = [
        position for position, digest in enumerate(input_digests) if digest in searched
    ]
    if positions:
        raise HoldoutLeakageError(  # no-echo-ok: row counts and positions
            f"{len(positions)} of {len(input_digests)} holdout row(s) repeat an "
            "input this function was optimized on (positions "
            f"{positions[:_MAX_POSITIONS_SHOWN]}). Score rows the search never saw."
        )


def _load(source: Any) -> Dataset:
    from traigent.core.optimized_function import OptimizedFunction

    # The optimizer's own loader; it needs ``self`` only for a static helper.
    return OptimizedFunction._dataset_from_source(cast(Any, OptimizedFunction), source)


@dataclass(frozen=True)
class HoldoutSplit:
    """A dataset split into the rows to search on and the locked final test."""

    search: Dataset = field(repr=False)
    holdout: Dataset = field(repr=False)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _holdout_positions(
    total: int,
    holdout_rows: Sequence[int] | None,
    count: int | None,
    fraction: float | None,
    seed: int | None,
) -> list[int]:
    if sum(value is not None for value in (holdout_rows, count, fraction)) != 1:
        raise ValueError("Give exactly one of holdout_rows, count or fraction.")
    if holdout_rows is not None:
        if seed is not None:
            raise ValueError("seed applies to count or fraction, not holdout_rows.")
        positions = list(holdout_rows)
        if not all(_is_int(i) and 0 <= i < total for i in positions):
            raise ValueError(  # no-echo-ok: row count
                f"holdout_rows must be row positions from 0 to {total - 1}."
            )
        if len(set(positions)) != len(positions):
            raise ValueError("holdout_rows names a position more than once.")
        return sorted(positions)
    if seed is None or not _is_int(seed):
        raise ValueError("count and fraction need an integer seed.")
    if fraction is not None:
        if not 0 < fraction < 1:
            raise ValueError("fraction must be between 0 and 1.")
        size = int(total * fraction)
    else:
        if count is None or not _is_int(count) or not 0 <= count <= total:
            raise ValueError(
                f"count must be an integer from 0 to {total}."
            )  # no-echo-ok: row count
        size = count
    return sorted(deterministic_index_order(total, seed)[:size])


def reserve_holdout(
    dataset: Any,
    *,
    holdout_rows: Sequence[int] | None = None,
    count: int | None = None,
    fraction: float | None = None,
    seed: int | None = None,
) -> HoldoutSplit:
    """Split ``dataset`` into search rows and a locked final test.

    Args:
        dataset: Anything ``eval_dataset`` accepts (Dataset, JSONL path, paths,
            or a list of rows).
        holdout_rows: Row positions (from 0) to hold out.
        count: Number of rows to hold out, chosen by ``seed``.
        fraction: Share of rows to hold out (rounded down), chosen by ``seed``.
        seed: Required with ``count`` or ``fraction``.

    Returns:
        A :class:`HoldoutSplit`. Its holdout rows cannot be optimized on in this
        process.

    Raises:
        ValueError: A side would be empty, or the selection arguments are wrong.
        HoldoutLeakageError: The same input appears on both sides.
    """
    full = _load(dataset)
    total = len(full.examples)
    held = _holdout_positions(total, holdout_rows, count, fraction, seed)
    held_set = set(held)
    kept = [i for i in range(total) if i not in held_set]
    if not held or not kept:
        raise ValueError(  # no-echo-ok: row counts
            f"Both sides need rows; got {len(kept)} search and {len(held)} holdout."
        )
    digests = _required_digests(full)
    held_digests = {digests[i] for i in held}
    leaked = [i for i in kept if digests[i] in held_digests]
    if leaked:
        leaked_digests = {digests[i] for i in leaked}
        partners = [i for i in held if digests[i] in leaked_digests]
        raise HoldoutLeakageError(  # no-echo-ok: row counts and positions
            f"{len(leaked)} search row(s) (positions {leaked[:_MAX_POSITIONS_SHOWN]}) "
            f"repeat the input of {len(partners)} holdout row(s) (positions "
            f"{partners[:_MAX_POSITIONS_SHOWN]}). Remove the duplicates, or hold "
            "them out together."
        )
    name = full.name or "dataset"
    search = subset_dataset(full, kept, f"{name}__search", "selection")
    # Copies, so that marking them as test data leaves the caller's rows as they were.
    originals = Dataset(
        examples=[copy.copy(example) for example in full.examples],
        name=full.name,
        description=full.description,
        metadata=dict(full.metadata or {}),
    )
    mark_derived(originals, full, range(total))
    holdout = subset_dataset(originals, held, f"{name}__holdout", SPLIT_TEST)
    _reserve_inputs(sorted(held_digests))
    return HoldoutSplit(search=search, holdout=holdout)


@dataclass(frozen=True)
class HoldoutConfigScore:
    """One configuration's aggregate result on the holdout."""

    config_fingerprint: str
    metrics: dict[str, float]
    failed_rows: int


@dataclass(frozen=True)
class PairedCounts:
    """Winner against baseline, row by row, on the primary objective."""

    wins: int
    losses: int
    ties: int
    #: Rows without a primary value on both sides (for example a failed call).
    unpaired: int


@dataclass(frozen=True)
class HoldoutGate:
    """The promotion gate's answer: the winner as candidate, baseline as incumbent."""

    decision: str
    reason: str


@dataclass(frozen=True)
class HoldoutScore:
    """The closed result of scoring a holdout: aggregates and counts only."""

    holdout_digest: str
    rows: int
    primary_metric: str
    orientation: str
    winner: HoldoutConfigScore
    baseline: HoldoutConfigScore | None
    baseline_name: str | None
    paired: PairedCounts | None
    gate: HoldoutGate | None
    #: 1 for the first opening of this holdout content, 2 for the next, and so on.
    opening_number: int
    #: Id of the run whose winner was scored; not in ``to_dict()``.
    optimization_id: str | None = None

    @property
    def reopened(self) -> bool:
        return self.opening_number > 1

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready aggregate fields (no configuration values, rows or names)."""
        payload = asdict(self)
        del payload["baseline_name"], payload["optimization_id"]
        payload["reopened"] = self.reopened
        return payload


def _fingerprint(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=repr)
    return "cfg:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _build_gate(
    func: OptimizedFunction, policy: PromotionPolicy | None
) -> tuple[PromotionGate, list[str]] | None:
    """The gate for ``func``'s objectives; refuses what it cannot judge."""
    if policy is None:
        return None
    if not isinstance(policy, PromotionPolicy):
        raise TypeError("gate_policy must be a PromotionPolicy.")
    if policy.chance_constraints:
        raise ValueError(
            "gate_policy has chance constraints, which a holdout score does not "
            "measure. Use a policy without them."
        )
    schema = func.objective_schema
    specs = []
    for name in func.objectives:
        definition = schema.get_objective(name) if schema is not None else None
        if definition is not None:
            specs.append(
                ObjectiveSpec(name, definition.orientation, band=definition.band)
            )
        else:
            from traigent.core.objective_directions import (
                resolve_objective_orientation,
            )

            specs.append(ObjectiveSpec(name, resolve_objective_orientation(name)))
    return PromotionGate(policy, specs), [spec.name for spec in specs]


def _rows_of(trial: Any) -> dict[str, Any]:
    entries = (getattr(trial, "metadata", None) or {}).get("example_results") or []
    rows = {}
    for entry in entries:
        get = entry.get if isinstance(entry, Mapping) else entry.__dict__.get
        rows[str(get("example_id"))] = get("metrics") or {}, bool(get("success"))
    return rows


def _paired_values(
    winner: dict[str, Any], baseline: dict[str, Any], metric: str
) -> list[tuple[float, float]]:
    pairs = []
    for row_id, (metrics, _) in winner.items():
        other = baseline.get(row_id, ({}, False))[0]
        if _is_number(metrics.get(metric)) and _is_number(other.get(metric)):
            pairs.append((float(metrics[metric]), float(other[metric])))
    return pairs


def _count_pairs(
    pairs: list[tuple[float, float]],
    total: int,
    orientation: str,
    band: tuple[Any, Any] | None,
) -> PairedCounts:
    def goodness(value: float) -> float:
        if band is not None:
            return -float(max(band[0] - value, 0.0, value - band[1]))
        return -value if orientation == "minimize" else value

    wins = sum(goodness(mine) > goodness(theirs) for mine, theirs in pairs)
    losses = sum(goodness(mine) < goodness(theirs) for mine, theirs in pairs)
    return PairedCounts(
        wins=wins,
        losses=losses,
        ties=len(pairs) - wins - losses,
        unpaired=total - len(pairs),
    )


def _config_score(
    trial: Any, config: Mapping[str, Any], reported: set[str]
) -> HoldoutConfigScore:
    return HoldoutConfigScore(
        config_fingerprint=_fingerprint(dict(config)),
        metrics={
            name: float(value)
            for name, value in (trial.metrics or {}).items()
            if name in reported and _is_number(value)
        },
        failed_rows=sum(not success for _, success in _rows_of(trial).values()),
    )


def _run_sync(coroutine: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()


def _winner_config(func: Any, result: Any) -> dict[str, Any]:
    winner = getattr(result, "best_config", None)
    if not winner:
        raise ValueError("The result selected no best configuration to score.")
    if list(result.objectives) != list(func.objectives):
        raise ValueError(
            "The result was optimized for different objectives than this "
            "function declares."
        )
    return dict(winner)


def score_holdout(
    func: OptimizedFunction,
    result: OptimizationResult,
    holdout: Any,
    *,
    baseline: Mapping[str, Any] | None = None,
    baseline_name: str = "baseline",
    gate_policy: PromotionPolicy | None = None,
    reopen_reason: str | None = None,
) -> HoldoutScore:
    """Score the selected winner of ``result`` on ``holdout``, once.

    A holdout with an input the search used is refused before anything is
    opened. Known to this check: the rows of every ``optimize()`` run of
    ``func`` in this process. For a result it did not produce here (loaded from
    disk, or resumed) the declared ``eval_dataset`` is checked too, but per-call,
    override and generated rows of that earlier run are not known. Inputs are
    matched exactly; ``compare()`` runs and other functions are not covered.

    Only the winner and, when given, ``baseline`` are evaluated, with the
    function's own evaluator and cost controls. The opening is recorded before
    the first agent call and keyed by the holdout's inputs, so it holds across
    restarts, and a failed evaluation still counts.

    Args:
        func: The ``@traigent.optimize`` function that produced ``result``.
        result: Its finished optimization result.
        holdout: ``HoldoutSplit.holdout``, or anything ``eval_dataset`` accepts.
        baseline: A configuration setting at least the winner's parameters.
        baseline_name: Local label for the baseline; not in ``to_dict()``.
        gate_policy: A ``PromotionPolicy``; needs ``baseline``.
        reopen_reason: Required to score a holdout a second time. Kept (first
            200 characters) only in the local record.

    Raises:
        HoldoutLeakageError: A holdout input was in the searched rows.
        HoldoutAlreadyOpenedError: Scored before and no ``reopen_reason``.
        HoldoutRecordError: The local record cannot be read or written.
        HoldoutEvaluationError: Evaluation failed after the holdout was opened.
    """
    config = _winner_config(func, result)
    configs = [config]
    if baseline is not None:
        if not isinstance(baseline, Mapping) or set(config) - set(baseline):
            raise ValueError(  # no-echo-ok: parameter names
                "baseline must be a configuration that sets every parameter of "
                f"the winner: {sorted(config)}."
            )
        configs.append(dict(baseline))
    elif gate_policy is not None:
        raise ValueError("gate_policy compares against a baseline; give one.")
    if reopen_reason is not None and not reopen_reason.strip():
        raise ValueError("reopen_reason must say why the holdout is reopened.")
    gate = _build_gate(func, gate_policy)

    source = _load(holdout)
    if not source.examples:
        raise ValueError("The holdout is empty.")
    input_digests = _required_digests(source)
    _refuse_searched(func, result, input_digests)
    dataset = copy.copy(source)
    dataset.examples = [copy.copy(example) for example in source.examples]
    declare_split(dataset, SPLIT_TEST)
    digest = _holdout_digest(input_digests)
    _reserve_inputs(input_digests)

    opening: list[int] = []

    def claim() -> None:
        opening.append(
            claim_opening(
                digest,
                rows=len(dataset.examples),
                config_fingerprint=_fingerprint(configs),
                reason=reopen_reason,
            )
        )

    async def evaluate() -> Any:
        token = _scoring.set(True)
        try:
            return await func._evaluate_on_holdout(
                configs, dataset, before_dispatch=claim
            )
        finally:
            _scoring.reset(token)

    _install_log_guard()
    try:
        comparison = _run_sync(evaluate())
        trials = [row.trials[0] for row in comparison.configs if row.trials]
        if (
            comparison.stop_reason is not None
            or len(trials) != len(configs)
            or any(trial.status.value != "completed" for trial in trials)
        ):
            raise HoldoutEvaluationError(  # no-echo-ok: closed stop reason
                "the evaluation did not finish for every configuration"
                f" (stop reason: {comparison.stop_reason})"
            )
    except Exception as exc:
        if not opening:
            raise
        detail = str(exc) if isinstance(exc, HoldoutEvaluationError) else None
        raise HoldoutEvaluationError(  # no-echo-ok: SDK text, exception type, a number
            f"Scoring the holdout failed: {detail or type(exc).__name__}. It still "
            f"counts as opening number {opening[0]}; scoring it again needs "
            "reopen_reason."
        ) from exc

    reported = {*func.objectives, *(func.metric_functions or {}), *_USAGE_METRICS}
    scores = [
        _config_score(trial, scored, reported)
        for trial, scored in zip(trials, configs, strict=True)
    ]
    paired = decision = None
    if baseline is not None:
        winner_rows, baseline_rows = (_rows_of(trial) for trial in trials)
        paired = _count_pairs(
            _paired_values(winner_rows, baseline_rows, comparison.primary_metric),
            len(dataset.examples),
            comparison.orientation,
            comparison.band,
        )
        if gate is not None:
            # An objective without a value on every row of both sides is left
            # out, which the gate treats as missing data and never promotes.
            winner_samples: dict[str, Any] = {}
            baseline_samples: dict[str, Any] = {}
            for name in gate[1]:
                pairs = _paired_values(winner_rows, baseline_rows, name)
                if len(pairs) == len(dataset.examples):
                    winner_samples[name] = [mine for mine, _ in pairs]
                    baseline_samples[name] = [theirs for _, theirs in pairs]
            answer = gate[0].evaluate(baseline_samples, winner_samples)
            decision = HoldoutGate(str(answer.decision), answer.reason)
    # A portal upload of the outcome would take HoldoutScore.to_dict() from here.
    return HoldoutScore(
        holdout_digest=digest,
        rows=len(dataset.examples),
        primary_metric=comparison.primary_metric,
        orientation=comparison.orientation,
        winner=scores[0],
        baseline=scores[1] if baseline is not None else None,
        baseline_name=baseline_name if baseline is not None else None,
        paired=paired,
        gate=decision,
        opening_number=opening[0],
        optimization_id=getattr(result, "optimization_id", None) or None,
    )
