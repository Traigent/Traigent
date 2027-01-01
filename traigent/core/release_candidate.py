"""Report the decision of a locked final test to the Traigent portal.

``report_decision`` sends one closed record: which published best-config version
was tested, what the promotion gate said, and digests that bind the two to the
searched space and the agent's code. No scores, rows or free text are sent.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from traigent.core.holdout import HoldoutScore, _fingerprint
from traigent.utils.exceptions import (
    ReleaseCandidateConflictError,
    ReleaseCandidateError,
)

if TYPE_CHECKING:
    from traigent.core.optimized_function import OptimizedFunction

_NO_GATE_RUN = "no_gate_run"
_GATE_DIGEST_FORMAT = "traigent-holdout-gate/1"
_VERDICTS = frozenset({"promote", "reject", "no_decision"})
_STATES = frozenset({"open", "accepted", "released", "superseded"})
_RECORDERS = frozenset({"person", "api_key"})
_REFUSAL_CODES = frozenset(
    {
        "invalid_request",
        "unauthenticated",
        "forbidden",
        "reference_not_found",
        "candidate_conflict",
        "internal_error",
    }
)
_CANDIDATE_REF = re.compile(r"release_candidate_[0-9a-f]{32}")
_OPAQUE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


@dataclass(frozen=True)
class ReleaseCandidate:
    """The stored record, as the server holds it.

    ``state`` is ``open``, ``accepted``, ``released`` or ``superseded`` at the
    time of this call.
    """

    candidate_ref: str
    environment: str
    best_config_id: str
    best_config_version: int
    candidate_fingerprint: str
    gate_result_digest: str
    configuration_space_digest: str
    agent_code_version: str
    gate_verdict: str
    recorded_at: str
    recorded_by_kind: str
    state: str


def _missing(what: str) -> ReleaseCandidateError:
    return ReleaseCandidateError(f"Cannot report the decision: {what}")


def _published_version(
    published: Mapping[str, Any], score: HoldoutScore
) -> tuple[str, int, str, Mapping[str, Any]]:
    """``(best_config_id, version, environment, config)`` of the publish answer."""
    from traigent.cloud.content_less import ENVIRONMENTS

    if not isinstance(published, Mapping):
        raise TypeError("published must be what publish_best_config() returned.")
    best_config_id = published.get("best_config_id")
    if not isinstance(best_config_id, str) or not _OPAQUE_ID.fullmatch(best_config_id):
        raise _missing("the published result has no usable best_config_id.")
    version = published.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise _missing("the published result has no version number.")
    environment = published.get("environment")
    if environment not in ENVIRONMENTS:
        raise _missing(  # no-echo-ok: fixed environment words
            "the published result's environment is not one of "
            f"{', '.join(sorted(ENVIRONMENTS))}."
        )
    spec = published.get("spec")
    config = spec.get("config") if isinstance(spec, Mapping) else None
    if not isinstance(config, Mapping) or not config:
        raise _missing("the published result has no configuration (spec.config).")
    if _fingerprint(dict(config)) != score.winner.config_fingerprint:
        raise _missing(
            "the published configuration is not the one the holdout score tested."
        )
    return best_config_id, version, str(environment), config


def _require_same_run(published: Mapping[str, Any], score: HoldoutScore) -> None:
    """Two runs can choose one configuration; only the published run's score counts."""
    provenance = published["spec"].get("provenance")
    run_id = (
        provenance.get("optimization_id") if isinstance(provenance, Mapping) else None
    )
    if not run_id or not score.optimization_id:
        raise _missing(
            "the optimization run of the published version or of the score is not "
            "known, so they cannot be matched."
        )
    if run_id != score.optimization_id:
        raise _missing(
            "the score is of another optimization run than the published version."
        )


def _gate(score: HoldoutScore) -> tuple[str, str]:
    """``(verdict, gate_result_digest)`` from the gate alone, never from a score."""
    if score.gate is None:
        return "no_decision", _NO_GATE_RUN
    if score.gate.decision not in _VERDICTS:
        raise _missing("the holdout score holds an unknown gate decision.")
    text = json.dumps(
        {"format": _GATE_DIGEST_FORMAT, "score": score.to_dict()},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return score.gate.decision, hashlib.sha256(text.encode("utf-8")).hexdigest()


def _candidate_fingerprint(config: Mapping[str, Any]) -> str:
    from traigent.runtime.model import E_COMPILER, RuntimeRequirementError
    from traigent.runtime.promotion_evidence import candidate_fingerprint

    try:
        return str(candidate_fingerprint(config))
    except RuntimeRequirementError as exc:
        if exc.code == E_COMPILER:
            raise _missing(
                "the configuration fingerprint needs tvl-spec: "
                "pip install 'traigent[runtime-tvl]'."
            ) from None
        raise _missing("the configuration cannot be fingerprinted.") from None


def _space_digest(
    func: OptimizedFunction,
    published: Mapping[str, Any],
    configuration_space: Mapping[str, Any] | None,
) -> str:
    """Digest of the space searched by the run that produced the published config."""
    from traigent.api.parameter_ranges import normalize_configuration_space
    from traigent.utils.artifact_fingerprints import config_space_digest

    provenance = published["spec"].get("provenance")
    run_id = (
        provenance.get("optimization_id") if isinstance(provenance, Mapping) else None
    )
    recorded = func._searched_space_digests.get(str(run_id))
    given = None
    if configuration_space is not None:
        space, _ = normalize_configuration_space(dict(configuration_space))
        given = config_space_digest(space)
        if given is None:
            raise _missing("configuration_space is empty or not plain JSON data.")
        if recorded is not None and recorded != given:
            raise _missing(
                "configuration_space differs from the space that run searched."
            )
    digest = recorded or given
    if digest is None:
        raise _missing(
            "the configuration space searched by that run is not known in this "
            "process; pass configuration_space= with the space it searched."
        )
    return str(digest)


def _code_version(func: OptimizedFunction) -> str:
    from traigent.tuning.code_version import resolve_code_version
    from traigent.tuning.errors import TuningError

    try:
        return str(resolve_code_version(None, func))
    except TuningError:
        raise _missing(
            "the agent code version cannot be determined; set "
            "TRAIGENT_AGENT_CODE_VERSION."
        ) from None


def _agent_ref(
    func: OptimizedFunction, published: Mapping[str, Any], explicit: str | None
) -> str:
    """The argument, else the publishing run's ref, else the declared one."""
    from traigent.cloud import content_less

    ref = explicit
    if ref is None:
        captured = func._csm._best_config_precondition
        provenance = published["spec"].get("provenance")
        # Only the capture of the run that published this version counts.
        if (
            isinstance(captured, Mapping)
            and isinstance(provenance, Mapping)
            and captured.get("session_id") is not None
            and captured.get("session_id") == provenance.get("source_session_id")
        ):
            ref = captured.get("agent_ref")
    if ref is None:
        options = getattr(func, "_content_less", None)
        try:
            ref = content_less.resolve_agent_ref(options)
        except content_less.ContentLessRefusal:
            raise _missing("agent_ref is not a valid agent reference.") from None
    if not ref:
        raise _missing(
            "the agent reference is not known; pass agent_ref= (the agentref_... "
            "value shown for the agent in the portal)."
        )
    if not content_less.is_well_formed_ref("agent", ref):
        raise _missing("agent_ref is not a valid agent reference.")
    return str(ref)


def _stored_record(payload: Any, sent: dict[str, Any]) -> ReleaseCandidate:
    """The record of a 201, checked to be the one that was sent."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(data, dict):
        names = ReleaseCandidate.__annotations__
        values: dict[str, Any] = {name: data.get(name) for name in names}
        ref, state = values["candidate_ref"], values["state"]
        recorded_at = values["recorded_at"]
        try:
            datetime.fromisoformat(str(recorded_at))
        except ValueError:
            recorded_at = None
        if (
            isinstance(ref, str)
            and _CANDIDATE_REF.fullmatch(ref)
            and isinstance(state, str)
            and state in _STATES
            and values["recorded_by_kind"] in _RECORDERS
            and isinstance(recorded_at, str)
            and all(values[name] == value for name, value in sent.items())
        ):
            return ReleaseCandidate(**values)
    raise ReleaseCandidateError(
        "The server's answer is not the record that was sent; check the portal."
    )


def _refusal(status: int, payload: Any) -> ReleaseCandidateError:
    """A typed error naming the status and, when it is a known one, the code."""
    raw = payload.get("error_code") if isinstance(payload, dict) else None
    code = raw if isinstance(raw, str) and raw in _REFUSAL_CODES else None
    if status == 409 and code == "candidate_conflict":
        return ReleaseCandidateConflictError(
            "This best-config version already has a different release candidate "
            "(HTTP 409, candidate_conflict). Publish a new version to report a "
            "different decision.",
            code=code,
        )
    return ReleaseCandidateError(
        f"The decision was not recorded (HTTP {status}{f', {code}' if code else ''}).",
        code=code,
    )


def report_decision(
    func: OptimizedFunction,
    published: Mapping[str, Any],
    score: HoldoutScore,
    *,
    agent_ref: str | None = None,
    configuration_space: Mapping[str, Any] | None = None,
) -> ReleaseCandidate:
    """Record the final-test decision of a published version in the portal.

    This only reports. It does not accept a release and does not move the live
    version; a person does that in the portal.

    Args:
        func: The ``@traigent.optimize`` function.
        published: What ``func.publish_best_config()`` returned.
        score: ``traigent.score_holdout(...)`` of the published run, from the
            first opening of its holdout. The verdict is its gate's decision;
            without a gate (no ``gate_policy``) it is ``no_decision`` with gate
            result ``no_gate_run``.
        agent_ref: The agent's ``agentref_...`` reference. Needed only when
            neither a content-less run, ``@optimize(agent_ref=...)`` nor
            ``TRAIGENT_AGENT_REF`` provides it.
        configuration_space: The space the run searched. Needed only when that
            run did not happen in this process (for example a loaded result).

    Returns:
        The stored :class:`ReleaseCandidate`. Sending the same decision again
        returns the same record.

    Raises:
        ReleaseCandidateError: A field cannot be determined, the score is of
            another run or of a reopened holdout (``code="holdout_reopened"``;
            nothing is sent), or the server refused.
        ReleaseCandidateConflictError: The version already has a different one.
        CloudEgressBlockedError: Offline mode or egress disabled.
        OptimizationOnlyRefusal: The workspace is ``optimization_only``.
        AuthenticationError: No usable credentials.
        CloudServiceError: No project, or the request failed.
    """
    from traigent.cloud.backend_client import get_backend_client
    from traigent.cloud.client import CloudEgressBlockedError

    if not isinstance(score, HoldoutScore):
        raise TypeError("score must be what traigent.score_holdout() returned.")
    if func.offline:
        raise CloudEgressBlockedError("report release candidate")
    if score.reopened:
        raise ReleaseCandidateError(
            "The holdout of this score was opened before: reserve new holdout "
            "rows to report a decision.",
            code="holdout_reopened",
        )
    best_config_id, version, environment, config = _published_version(published, score)
    _require_same_run(published, score)
    verdict, gate_digest = _gate(score)
    body: dict[str, Any] = {
        "environment": environment,
        "best_config_id": best_config_id,
        "best_config_version": version,
        "candidate_fingerprint": _candidate_fingerprint(config),
        "gate_result_digest": gate_digest,
        "configuration_space_digest": _space_digest(
            func, published, configuration_space
        ),
        "agent_code_version": _code_version(func),
        "gate_verdict": verdict,
    }
    ref = _agent_ref(func, published, agent_ref)
    client = get_backend_client(enable_fallback=False)
    status, payload = client.report_release_candidate_sync(ref, body)
    if status != 201:
        raise _refusal(status, payload)  # no-echo-ok: status and closed code
    return _stored_record(payload, body)
