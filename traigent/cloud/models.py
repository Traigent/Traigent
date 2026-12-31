"""Data models for backend integration and reserved cloud APIs.

This module contains all the data classes used for communication between
the Traigent client and backend services. Agent-based remote execution models
are reserved for a future cloud release.
"""

# Traceability: CONC-Layer-Infra CONC-Quality-Reliability FUNC-CLOUD-HYBRID FUNC-AGENTS REQ-CLOUD-009 REQ-AGNT-013

from __future__ import annotations

import copy
import hashlib
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from types import SimpleNamespace
from typing import Any, Literal

# Single source of truth for trial status (issue #1302 AC4): the public SDK
# enum lives in ``traigent.api.types``. Re-export it here so the cloud layer and
# the public API can never drift into two disagreeing ``TrialStatus`` enums.
from traigent.api.types import TrialStatus as TrialStatus
from traigent.cloud.smart_pruning import normalize_smart_pruning_options
from traigent.evaluators.base import Dataset
from traigent.utils.artifact_fingerprints import (
    EVALUATOR_CODE_DIGEST_RE,
    artifact_fingerprints_to_wire,
)


class OptimizationSessionStatus(Enum):
    """Status of an optimization session (session-lifecycle vocabulary).

    NOTE: This is the SESSION lifecycle, distinct from the run-lifecycle vocab
    the backend expects on the experiment-run / configuration-run status PUT
    endpoints (see ``traigent.cloud.api_operations`` — issue #1302). Do not send
    these members on a run/config status update.

    Values are lowercase, but the inbound deserializers tolerate the backend's
    UPPER-case responses via ``traigent.cloud.client._coerce_enum``.
    """

    PENDING = "pending"
    CREATED = "created"
    INITIALIZING = "initializing"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


@dataclass
class SessionObjectiveDefinition:
    """Typed objective definition for interactive cloud sessions."""

    metric: str
    direction: str | None = None
    band: dict[str, Any] | None = None
    test: str | None = None
    alpha: float | None = None
    weight: float | None = None

    def __post_init__(self) -> None:
        """Validate mutually exclusive objective modes."""
        if self.band is not None and self.direction is not None:
            raise ValueError(
                "SessionObjectiveDefinition: 'band' and 'direction' are mutually exclusive."
            )
        if self.band is None and self.direction is None:
            raise ValueError(
                "SessionObjectiveDefinition: one of 'band' or 'direction' must be provided."
            )
        if (self.test is not None or self.alpha is not None) and self.band is None:
            raise ValueError(
                "SessionObjectiveDefinition: 'test' and 'alpha' require 'band' to be set."
            )


@dataclass
class OptimizationRequest:
    """Request to start an optimization."""

    function_name: str
    dataset: Dataset
    configuration_space: dict[str, Any]
    objectives: list[str]
    max_trials: int = 10  # Changed default from 50 to 10
    target_cost_reduction: float = 0.65
    user_id: str | None = None
    billing_tier: str = "standard"
    metadata: dict[str, Any] = field(default_factory=dict)
    agent_specification: AgentSpecification | None = None


@dataclass
class OptimizationResponse:
    """Response from optimization service."""

    request_id: str
    best_config: dict[str, Any]
    best_metrics: dict[str, float]
    trials_count: int
    optimization_time: float
    cost_reduction: float
    subset_used: bool
    billing_info: dict[str, Any]
    status: str
    subset_size: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizationSession:
    """Represents a stateful optimization session for client-side execution."""

    session_id: str
    function_name: str
    configuration_space: dict[str, Any]
    objectives: list[str]
    max_trials: int
    status: OptimizationSessionStatus
    created_at: datetime
    updated_at: datetime
    completed_trials: int = 0
    best_config: dict[str, Any] | None = None
    best_metrics: dict[str, float] | None = None
    optimization_strategy: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_complete(self) -> bool:
        """Check if optimization session is complete."""
        return self.status in [
            OptimizationSessionStatus.COMPLETED,
            OptimizationSessionStatus.FAILED,
            OptimizationSessionStatus.CANCELLED,
        ]

    def can_continue(self) -> bool:
        """Check if session can accept more trials."""
        return (
            self.status == OptimizationSessionStatus.ACTIVE
            and self.completed_trials < self.max_trials
        )


@dataclass
class SessionSummary:
    """Lightweight summary of a session from ``GET /api/v1/sessions``.

    Returned by :meth:`traigent.cloud.client.TraigentCloudClient.list_sessions`.
    Maps the backend session-list contract
    (``optimization/optimization_session_list_response_schema.json``):
    ``session_id`` and
    ``status`` are always present; ``created_at`` / ``progress`` when the server
    provides them. Forward-compatible — any additional server fields are kept in
    ``extra`` rather than dropped, so the SDK can enumerate and clean up orphaned
    sessions without a release per new field.
    """

    session_id: str
    status: str
    created_at: str | None = None
    progress: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionSummary:
        """Build a summary from one backend session object, tolerating extras."""
        known = {"session_id", "status", "created_at", "progress"}
        progress = data.get("progress")
        return cls(
            session_id=str(data.get("session_id", "")),
            status=str(data.get("status", "")),
            created_at=data.get("created_at"),
            progress=progress if isinstance(progress, dict) else None,
            extra={k: v for k, v in data.items() if k not in known},
        )


@dataclass
class DatasetSubsetIndices:
    """Indices for selecting a subset of the dataset."""

    indices: list[int]
    selection_strategy: str
    confidence_level: float
    estimated_representativeness: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialSuggestion:
    """Suggestion for the next trial in client-side execution."""

    trial_id: str
    session_id: str
    trial_number: int
    config: dict[str, Any]
    dataset_subset: DatasetSubsetIndices
    exploration_type: str  # "exploration", "exploitation", "verification"
    priority: int = 1
    estimated_duration: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialResultSubmission:
    """Client submission of trial results."""

    session_id: str
    trial_id: str
    metrics: dict[str, float]
    duration: float
    status: TrialStatus
    error_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# Contract caps from TraigentSchema optimization_endpoints.json. `agent_key` stops
# at the backend's agent-name storage limit rather than function_name's 512.
NARRATIVE_MAX_AGENT_KEY = 255
NARRATIVE_MAX_RUN_TITLE = 512
NARRATIVE_MAX_RUN_DESCRIPTION = 4000


def session_narrative_to_wire(session_request: Any) -> dict[str, str]:
    """Serialize agent identity + per-run narrative for /api/v1/sessions.

    ONE serializer for every path that builds a session-create body. There used to
    be two: the orchestrator payload emitted these fields and ``CloudClient``'s
    direct serializer silently dropped them, so a caller who set ``agent_key`` on a
    ``SessionCreationRequest`` got a body without it — and the backend fell back to
    resolving identity from ``function_name``, which for a titled run is the exact
    cohort fragmentation this feature exists to prevent. A field declared on the
    request dataclass but discarded on the wire is worse than an absent feature: it
    looks like it works.

    Titles and descriptions are truncated to their caps — losing the tail of a label
    is cosmetic. ``agent_key`` is NEVER truncated: shortening an identity would let
    two distinct agents collide on a shared prefix and silently merge their two
    optimization histories into one. An over-length key is passed through for the
    server to reject.
    """
    wire: dict[str, str] = {}
    for attr, cap in (
        ("agent_key", None),
        ("run_title", NARRATIVE_MAX_RUN_TITLE),
        ("run_description", NARRATIVE_MAX_RUN_DESCRIPTION),
    ):
        value = getattr(session_request, attr, None)
        if not isinstance(value, str):
            continue
        cleaned = value.strip()
        if not cleaned:
            continue
        wire[attr] = cleaned if cap is None else cleaned[:cap]
    return wire


def session_task_type_to_wire(session_request: Any) -> dict[str, str]:
    """Serialize the coarse ``task_type`` hint for /api/v1/sessions.

    ONE serializer for both session-create paths, for the same reason
    ``session_narrative_to_wire`` exists: a field declared on the request
    dataclass but dropped by one serializer looks like it works and does not.
    This hint is what lets the backend's anchor policy designate a verifiable
    anchor (``mcq_exact`` today) for a run -- without it every real run audits
    as ``no_anchor_designation``, which is what happened to the first outcome
    cells ever written on 2026-09-03.

    Whitespace is stripped; an empty hint is omitted (the schema forbids the
    empty string). Nothing else is normalized here -- the server owns the
    vocabulary and maps unknown values to "no anchor".
    """
    value = getattr(session_request, "task_type", None)
    if not isinstance(value, str):
        return {}
    cleaned = value.strip()
    return {"task_type": cleaned} if cleaned else {}


def session_g1_required_to_wire(session_request: Any) -> dict[str, Any]:
    """The closed G1 intent flag for the run-registration request.

    Exactly ``{"snapshot_g1_required": True}`` when the request declares G1
    intent, else ``{}`` (the key is absent, never ``False``). A boolean only:
    nothing from the snapshot, the manifest or the client evidence crosses.
    Without it the Backend issues the plain certificate at run completion and a
    later ``certify bind`` can never upgrade it. Shared by both session-create
    serializers so neither can drop the flag.

    ``snapshot_g1_deadline_days`` (a plain integer 1-30) rides along only with
    the flag and only when set; omitted otherwise (the Backend default applies).
    """
    if getattr(session_request, "snapshot_g1_required", False) is True:
        wire: dict[str, Any] = {"snapshot_g1_required": True}
        days = getattr(session_request, "snapshot_g1_deadline_days", None)
        if isinstance(days, int) and not isinstance(days, bool) and 1 <= days <= 30:
            wire["snapshot_g1_deadline_days"] = days
        return wire
    return {}


DATASET_ID_MAX_LENGTH = 255

# Placeholder values other SDK code paths fall back to when the caller never
# supplied a real label (``Dataset.name`` defaults to the literal ``"dataset"``;
# various call sites default ``evaluation_set`` to ``"default"`` /
# ``"default_evaluation"``; ``load_inline_dataset`` names every inline list
# ``"inline_dataset"``). Promoting one of these to a declared dataset identity
# would be exactly the collision bug this feature exists to prevent: every
# unnamed dataset would share one fabricated identity instead of sending no
# identity at all -- e.g. two unrelated inline example lists for one agent
# would merge into a single history cohort. Compared case-insensitively,
# stripped. An EXPLICIT ``dataset_id`` bypasses this set entirely.
_DEFAULT_DATASET_LABEL_SENTINELS = frozenset(
    {"dataset", "unknown", "default", "default_evaluation", "inline_dataset"}
)

#: Local-record metadata key holding the declared dataset identity a live
#: session-create would have sent (the exact ``session_dataset_identity_to_wire``
#: dict). Offline/fallback sessions persist it at creation so ``traigent sync``
#: can send the same identity later without re-deriving it.
DECLARED_DATASET_IDENTITY_METADATA_KEY = "declared_dataset_identity"

# Invisible characters that must never sit inside a dataset identity. Two ids
# that look identical on screen but differ by a zero-width space are two
# identities, which splits one dataset's history in exactly the way this
# feature exists to prevent. C0/C1 controls are Unicode category "Cc"; the set
# below adds the zero-width and BiDi format characters that carry no visible
# width. Kept byte-identical to the JS SDK's rule so the two clients cannot
# mint different ids for the same name.
_INVISIBLE_IDENTITY_CHARS = frozenset("​‌‍‎‏  ﻿")


def _is_invisible_identity_char(char: str) -> bool:
    """True for a C0/C1 control or a zero-width/BiDi format character."""
    return char in _INVISIBLE_IDENTITY_CHARS or unicodedata.category(char) == "Cc"


def _canonical_identity_text(value: str) -> str:
    """Strip, then NFC-normalize.

    NFC is the canonical composed form, so the composed and decomposed
    spellings of one name ("café" written with U+00E9 or with e + U+0301) land
    on ONE identity instead of silently splitting a dataset's history. Pure
    ASCII is unchanged by NFC, so an existing label like ``support-v1`` keeps
    byte-identical identity and nothing is reminted.
    """
    return unicodedata.normalize("NFC", value.strip())


def normalize_declared_dataset_id(value: Any) -> str | None:
    """Validate an EXPLICIT dataset id: stripped, NFC, non-blank, <= 255 chars.

    ``None`` stays ``None``. Anything else invalid raises ``ValueError`` --
    an explicit id is the caller's assertion, so it is never truncated or
    rewritten. Invisible characters are REJECTED here rather than removed, for
    the same reason: silently editing the caller's id would hand back an
    identity they never chose. (A derived LABEL takes the opposite route and is
    cleaned -- see ``_clean_derived_label`` -- because a user's dataset name
    must never make a run fail.) The length cap is applied AFTER normalizing,
    since NFC can change the code-point count.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("dataset_id must be a non-blank string")
    cleaned: str = _canonical_identity_text(value)
    if not cleaned:
        raise ValueError("dataset_id must be a non-blank string")
    for index, char in enumerate(cleaned):
        if _is_invisible_identity_char(char):
            raise ValueError(
                "dataset_id must not contain control or zero-width characters: "
                f"found U+{ord(char):04X} at position {index}"
            )
    if len(cleaned) > DATASET_ID_MAX_LENGTH:
        raise ValueError(
            f"dataset_id must be at most {DATASET_ID_MAX_LENGTH} characters"
        )
    return cleaned


def declared_dataset_identity(
    dataset_id: str | None, dataset_label: str | None
) -> dict[str, str]:
    """The identity a session-create would send for this explicit id / label.

    Same rule as ``session_dataset_identity_to_wire`` applied to a request
    whose ``dataset_metadata.name`` and ``metadata.evaluation_set`` both carry
    ``dataset_label`` (which is how the connected path builds it).
    """
    return session_dataset_identity_to_wire(
        SimpleNamespace(
            dataset_id=dataset_id,
            dataset_metadata={"name": dataset_label},
            metadata={"evaluation_set": dataset_label},
        )
    )


def dataset_identity_from_record(value: Any) -> dict[str, str]:
    """Read a persisted declared identity back, never inventing one.

    Returns the wire fields only when the record holds a well-formed declared
    identity; a legacy record (key absent) or a malformed value yields ``{}``.
    """
    if not isinstance(value, Mapping):
        return {}
    if value.get("dataset_id_source") != "declared":
        return {}
    dataset_id = value.get("dataset_id")
    if not isinstance(dataset_id, str):
        return {}
    cleaned = dataset_id.strip()
    if not cleaned or len(cleaned) > DATASET_ID_MAX_LENGTH:
        return {}
    return {"dataset_id_source": "declared", "dataset_id": cleaned}


def _clean_derived_label(value: Any) -> str | None:
    """Canonical identity for a DERIVED label, or ``None`` when it declares none.

    Same canonical space as an explicit id (strip + NFC) so the two routes can
    never mint different ids for one name. Invisible characters are REMOVED
    rather than rejected: this value is a user's dataset name, and a stray
    zero-width character in it must never fail their run. Cleaning happens
    BEFORE the placeholder check, so an invisibly-decorated ``inline_dataset``
    is still recognised as the sentinel it is. A label left empty by cleaning
    declares nothing -- absence stays absence.
    """
    if not isinstance(value, str):
        return None
    cleaned = "".join(
        char
        for char in _canonical_identity_text(value)
        if not _is_invisible_identity_char(char)
    ).strip()
    if not cleaned:
        return None
    if cleaned.lower() in _DEFAULT_DATASET_LABEL_SENTINELS:
        return None
    return cleaned


def _derive_default_dataset_id(session_request: Any) -> str | None:
    """Derive a stable dataset id from a declared LABEL only -- never from
    example content. Two labels checked, in order:

    1. ``dataset_metadata["name"]`` -- the SDK's own ``Dataset.name``, when
       the caller propagated it (e.g. via
       ``dataset_converter.create_privacy_metadata``).
    2. ``metadata["evaluation_set"]`` -- an explicit caller-set eval-set tag.

    Either is blessed by the owner as a legitimate declared identity: it is
    computed from a label/path, not content, so editing the dataset's
    examples never changes it. Placeholder defaults (see
    ``_DEFAULT_DATASET_LABEL_SENTINELS``) are never promoted to an identity --
    absence must stay absence.
    """
    dataset_metadata = getattr(session_request, "dataset_metadata", None) or {}
    if isinstance(dataset_metadata, dict):
        name = _clean_derived_label(dataset_metadata.get("name"))
        if name is not None:
            return name

    metadata = getattr(session_request, "metadata", None) or {}
    if isinstance(metadata, dict):
        evaluation_set = _clean_derived_label(metadata.get("evaluation_set"))
        if evaluation_set is not None:
            return evaluation_set

    return None


# A derived identity is a LABEL, and a label can be longer than the backend's
# 255-character cap on ``dataset_id`` (``_validate_identity_scalars`` in
# ``traigent_session_routes.py`` rejects anything longer). Cutting the label to
# fit is what this constant used to be for, and cutting is a correctness bug:
# two labels sharing a 255-character prefix cut down to the SAME identity, so
# two unrelated datasets converge on one Benchmark row and their optimization
# histories silently merge. Paths make that concrete rather than theoretical --
# a deeply nested path is blessed as an identity, and sibling paths differ only
# in their final segment.
#
# So an over-long label is folded into a digest of the WHOLE label instead.
# That keeps every property identity requires: deterministic (the same label
# always yields the same id), stable across content edits (it reads the label,
# never the examples), and collision-free in practice.
#
# Only the over-long case is folded. Hashing every derived label would remint
# the identity of every dataset already linked with a plain label and split its
# history at the upgrade -- the exact damage this guards against.
_DERIVED_DATASET_ID_DIGEST_PREFIX = "lbl1:"


def _bounded_derived_dataset_id(label: str) -> str:
    """Return ``label`` when it fits the backend cap, else a digest of all of it."""
    if len(label) <= DATASET_ID_MAX_LENGTH:
        return label
    digest = hashlib.sha256(label.encode("utf-8")).hexdigest()
    return f"{_DERIVED_DATASET_ID_DIGEST_PREFIX}{digest}"


def session_dataset_identity_to_wire(session_request: Any) -> dict[str, str]:
    """Serialize the declared dataset identity for the TYPED /api/v1/sessions
    contract only (the backend validates ``dataset_id``/``dataset_id_source``
    only on the typed create path -- see ``_validate_identity_fields`` in
    ``traigent_session_routes.py``, gated ``if typed``).

    Correction from the content-fingerprint-as-identity design: identity must
    be DECLARED and STABLE, exactly like agent identity. A content fingerprint
    changes every time an example is added or a label is fixed, which would
    silently split a user's optimization history. So this function NEVER
    reads example content -- only ``session_request.dataset_id`` (explicit,
    wins) or a label-derived default (see ``_derive_default_dataset_id``).
    The content fingerprint keeps shipping separately, in
    ``artifact_fingerprints["dataset"]`` -- it remains valuable PROVENANCE
    (did the content drift?) but is no longer identity.

    Emits ``{"dataset_id_source": "declared", "dataset_id": <id>}`` when an
    id is available. An explicit id is sent verbatim (already length-validated
    at construction); a DERIVED label longer than the backend's 255-character
    cap is folded into a digest of the whole label rather than cut to fit --
    see ``_bounded_derived_dataset_id``. Emits nothing when there is no
    explicit id and no label to derive one from -- absence stays absence, no
    identity is invented.
    """
    explicit = getattr(session_request, "dataset_id", None)
    dataset_id = (
        explicit.strip() if isinstance(explicit, str) and explicit.strip() else None
    )
    if dataset_id is None:
        dataset_id = _derive_default_dataset_id(session_request)
        if dataset_id:
            # Only a DERIVED label is folded. An explicit id is the caller's own
            # assertion and is length-validated at construction
            # (``SessionCreationRequest.__post_init__``), so it is never rewritten
            # here -- silently substituting a digest for an id the caller chose
            # would make their identity unpredictable.
            dataset_id = _bounded_derived_dataset_id(dataset_id)
    if not dataset_id:
        return {}
    return {
        "dataset_id_source": "declared",
        "dataset_id": dataset_id,
    }


_IDENTITY_ARTIFACT_KEYS = ("agent", "dataset", "evaluator", "config_space")
EvaluatorIdSource = Literal["registered", "declared", "unknown"]


def _artifact_version_from_fp1(value: Any) -> dict[str, str | None]:
    """Map one already-sanitized fp1 value to the Schema artifact slot.

    The existing fingerprint serializer is the content-egress boundary.  This
    function only changes the envelope: a valid ``fp1:<hex>`` value becomes the
    identity-v2 ``sha256:<hex>`` digest, while absence and invalid values remain
    explicit unknowns.  No caller value is copied into the wire object.
    """
    if isinstance(value, str) and value.startswith("fp1:") and len(value) == 68:
        digest = value[4:]
        if all(character in "0123456789abcdef" for character in digest):
            return {"schema": "fp1", "digest": f"sha256:{digest}", "state": "verified"}
    return {"schema": "fp1", "digest": None, "state": "unknown"}


def session_content_identity_to_wire(session_request: Any) -> dict[str, Any]:
    """The top-level ``content_identity`` session-create field, when the SDK built one.

    A deep copy of the SDK-built object (``traigent.identity.run``); nothing is
    derived from the request here. Omitted entirely when absent, so a request
    without content identity serializes exactly as before.
    """
    value = getattr(session_request, "content_identity", None)
    if not isinstance(value, dict) or not value:
        return {}
    return {"content_identity": copy.deepcopy(value)}


def session_identity_v2_to_wire(session_request: Any) -> dict[str, Any]:
    """Serialize the typed session's explicit identity-v2 declaration.

    Agent identity comes only from the explicit stable ``agent_key``.  Dataset
    identity uses the existing declared-label rules, and evaluator identity is
    emitted for either explicit evaluator spelling, canonicalized to
    ``evaluator_id`` for the v2 contract.  The older
    ``artifact_fingerprints`` object remains a separate compatibility field;
    these four slots are its content-free provenance projection.
    """
    agent_key = getattr(session_request, "agent_key", None)
    agent_id = (
        agent_key.strip() if isinstance(agent_key, str) and agent_key.strip() else None
    )
    dataset = session_dataset_identity_to_wire(session_request)
    dataset_id = dataset.get("dataset_id")
    artifact_versions = _artifact_versions_to_wire(session_request)
    evaluator_id = _declared_evaluator_id(session_request)
    evaluator_id_source = getattr(session_request, "evaluator_id_source", None)
    if evaluator_id_source is None:
        evaluator_id_source = "registered" if evaluator_id is not None else "unknown"

    identity: dict[str, Any] = {
        "identity_version": 2,
        "agent_id": agent_id,
        "agent_id_source": "declared" if agent_id is not None else "unknown",
        "dataset_id": dataset_id if isinstance(dataset_id, str) else None,
        "dataset_id_source": "declared" if isinstance(dataset_id, str) else "unknown",
        "evaluator_id_source": evaluator_id_source,
        "artifact_versions": artifact_versions,
    }
    if evaluator_id is not None:
        identity["evaluator_id"] = evaluator_id
    else:
        _add_evaluator_code_digest(identity, session_request, evaluator_id_source)
    return identity


def _artifact_versions_to_wire(
    session_request: Any,
) -> dict[str, dict[str, str | None]]:
    """The four identity-v2 artifact slots derived from the sanitized fingerprints."""
    artifact_fingerprints = (
        artifact_fingerprints_to_wire(
            getattr(session_request, "artifact_fingerprints", None)
        )
        or {}
    )
    return {
        key: _artifact_version_from_fp1(artifact_fingerprints.get(key))
        for key in _IDENTITY_ARTIFACT_KEYS
    }


def _declared_evaluator_id(session_request: Any) -> str | None:
    """The stripped evaluator id, falling back to the definition-id spelling."""
    evaluator_id = getattr(session_request, "evaluator_id", None)
    if not isinstance(evaluator_id, str) or not evaluator_id.strip():
        evaluator_id = getattr(session_request, "evaluator_definition_id", None)
    return (
        evaluator_id.strip()
        if isinstance(evaluator_id, str) and evaluator_id.strip()
        else None
    )


def _add_evaluator_code_digest(
    identity: dict[str, Any], session_request: Any, evaluator_id_source: Any
) -> None:
    """Add the code digest to ``identity`` when no evaluator id alias exists.

    Code evaluator identity (TraigentSchema evaluator_code_digest): typed v2
    shape only, and only INSTEAD of every evaluator id alias -- an id could
    carry a customer label next to a code identity. ``evaluator_id_source`` is
    then "unknown" (set by the caller), which the schema allows.
    """
    code_digest = getattr(session_request, "evaluator_code_digest", None)
    if (
        isinstance(code_digest, str)
        and EVALUATOR_CODE_DIGEST_RE.fullmatch(code_digest)
        and evaluator_id_source == "unknown"
        and not getattr(session_request, "evaluator_ref", None)
    ):
        identity["evaluator_code_digest"] = code_digest


@dataclass
class SessionCreationRequest:
    """Request to create a new optimization session."""

    function_name: str | None = None
    # Stable agent identity. When present the backend resolves the owning agent
    # from this alone, so a per-run `run_title` can never move the run into a
    # different (agent, dataset) optimization history.
    agent_key: str | None = None
    # Author-supplied per-run narrative: what this run tests, and why. Labels only —
    # never identity, cohorting, scoring, or guidance inputs.
    run_title: str | None = None
    run_description: str | None = None
    configuration_space: dict[str, Any] | None = None
    objectives: Sequence[str | SessionObjectiveDefinition | dict[str, Any]] | None = (
        None
    )
    dataset_metadata: dict[str, Any] | None = None  # Size, type, characteristics
    max_trials: int | None = 10  # Changed default to 10 and allow None
    budget: dict[str, Any] | None = None
    constraints: dict[str, Any] | None = None
    default_config: dict[str, Any] | None = None
    warm_start_from: str | None = None
    smart_pruning: dict[str, Any] | None = None
    promotion_policy: dict[str, Any] | None = None
    # Content-free TVL governance summary (RFC 0001 P8): cvar names/types/
    # governed flags only — built by traigent.cloud.governance, never ad hoc.
    tvl_governance: dict[str, Any] | None = None
    optimization_strategy: dict[str, Any] | None = None
    user_id: str | None = None
    billing_tier: str = "standard"
    metadata: dict[str, Any] = field(default_factory=dict)
    artifact_fingerprints: dict[str, str | None] | None = None
    fingerprint_meta: dict[str, Any] | None = None
    # Explicit backend evaluator-definition identity when the caller has one.
    # Do not synthesize this from a callable: unregistered evaluators remain
    # content-addressed through artifact_fingerprints.evaluator.
    evaluator_id: str | None = None
    evaluator_definition_id: str | None = None
    #: Coarse task category (``multiple_choice``, ``text2sql``, ...). The server
    #: maps it to an evaluator-quality anchor policy; the client never names an
    #: anchor. Serialized by ``session_task_type_to_wire`` on every path.
    task_type: str | None = None
    # Explicit, DECLARED dataset identity -- a label or path the caller keeps
    # stable across content edits, exactly like agent identity is never
    # derived from an agent's code. Never synthesize this from example
    # content: that was the bug (a content fingerprint silently changes
    # identity when a dataset is edited). When unset, a label-derived default
    # is computed at serialization time (see
    # ``_derive_default_dataset_id`` / ``session_dataset_identity_to_wire``).
    # The content fingerprint keeps shipping separately as
    # artifact_fingerprints["dataset"] -- provenance, not identity.
    dataset_id: str | None = None
    # Alternative parameter names for test compatibility
    problem_type: str | None = None
    # Explicit provenance for evaluator_id. Kept last to preserve positional
    # construction compatibility. Existing ids default to registered; callers
    # may declare a logical id without claiming a registered evaluator version.
    evaluator_id_source: EvaluatorIdSource | None = None
    # Content identity v1 (TraigentSchema docs/identity/content-identity-v1.md):
    # the SDK-declared base agent version and dataset root, sent as a top-level
    # ``content_identity`` object on the typed session-create body -- the same
    # shape the JS SDK sends -- until milestone M3 gives it a typed contract.
    # Digests, ids, revisions and project-relative file names only.
    content_identity: dict[str, Any] | None = None
    # Content-less session create (phase 3 group 1): ``ContentLessOptions`` from
    # ``optimize(content_less=..., agent_ref=..., environment=...)``. ``None`` = the
    # legacy request, byte for byte, unless TRAIGENT_CONTENT_LESS opts the process in.
    content_less: Any = None
    # Crew declaration (``CrewDeclaration`` from ``optimize(crew=..., role=...)``).
    # Content: serialized ONLY as ``metadata.crew_declaration`` on the wire, never into
    # ``metadata`` here, so no local record, active-session mirror or log carries it.
    crew_declaration: Any = None
    # ecd1 digest of the user-code scorer that actually runs (wire form
    # ``sha256:<64 hex>``); see ``effective_evaluator_code_identity``. Identifies,
    # never validates. Typed/v2 shape only; content-less drops it.
    evaluator_code_digest: str | None = None
    #: G1 intent (``ExecutionOptions.snapshot_certificate``, online run, readiness
    #: available). Serialized by ``session_g1_required_to_wire`` as the closed
    #: boolean ``snapshot_g1_required``; never anything else about the snapshot.
    snapshot_g1_required: bool = False
    #: Optional co-sign deadline (days, 1-30) sent only with the flag above.
    snapshot_g1_deadline_days: int | None = None
    #: ``ExampleUpload`` of a run with ``upload_examples`` on. Content: serialized
    #: only as the typed create's ``evaluation_examples``, never into ``metadata``.
    evaluation_examples: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Handle default values and alternative parameter names."""
        SessionCreationRequest._normalize_evaluator_fields(self)
        self.dataset_id = normalize_declared_dataset_id(self.dataset_id)
        if self.function_name is None:
            self.function_name = "test_function"
        if self.configuration_space is None:
            self.configuration_space: dict[str, Any] = {}
        if self.objectives is None:
            self.objectives: list[Any] = []
        if self.dataset_metadata is None:
            self.dataset_metadata: dict[str, Any] = {"size": 100, "type": "test"}
        self.smart_pruning = normalize_smart_pruning_options(self.smart_pruning)
        # Ensure max_trials is never None
        if self.max_trials is None:
            self.max_trials = 10

    def _normalize_evaluator_ids(self) -> None:
        normalized_evaluator_ids: dict[str, str | None] = {}
        for field_name, value in {
            "evaluator_id": self.evaluator_id,
            "evaluator_definition_id": self.evaluator_definition_id,
        }.items():
            if value is None:
                normalized_evaluator_ids[field_name] = None
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-blank string")
            elif len(value.strip()) > 200:
                raise ValueError(f"{field_name} must be at most 200 characters")
            else:
                normalized_evaluator_ids[field_name] = value.strip()
        if (
            normalized_evaluator_ids["evaluator_id"] is not None
            and normalized_evaluator_ids["evaluator_definition_id"] is not None
        ):
            raise ValueError(
                "evaluator_id and evaluator_definition_id are aliases; provide only one"
            )
        self.evaluator_id = normalized_evaluator_ids["evaluator_id"]
        self.evaluator_definition_id = normalized_evaluator_ids[
            "evaluator_definition_id"
        ]

    def _normalize_evaluator_fields(self) -> None:
        SessionCreationRequest._normalize_evaluator_ids(self)
        if self.evaluator_id_source is not None and self.evaluator_id_source not in {
            "registered",
            "declared",
            "unknown",
        }:
            raise ValueError(
                "evaluator_id_source must be registered, declared, or unknown"
            )
        evaluator_id = self.evaluator_id or self.evaluator_definition_id
        if evaluator_id is None:
            if self.evaluator_id_source in {"registered", "declared"}:
                raise ValueError(
                    "evaluator_id_source registered or declared requires an evaluator id"
                )
            self.evaluator_id_source = "unknown"
        else:
            if self.evaluator_id_source == "unknown":
                raise ValueError(
                    "evaluator_id_source unknown cannot be used with an evaluator id"
                )
            self.evaluator_id_source = self.evaluator_id_source or "registered"
        if self.evaluator_code_digest is not None and not (
            isinstance(self.evaluator_code_digest, str)
            and EVALUATOR_CODE_DIGEST_RE.fullmatch(self.evaluator_code_digest)
        ):
            raise ValueError("evaluator_code_digest must be sha256:<64 lowercase hex>")


@dataclass
class SessionCreationResponse:
    """Response after creating an optimization session."""

    session_id: str
    status: OptimizationSessionStatus
    optimization_strategy: dict[str, Any]
    estimated_duration: float | None = None
    billing_estimate: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Closed crew binding (status + ids only); ``unknown`` when absent or malformed.
    crew_binding: Any = None


@dataclass
class NextTrialRequest:
    """Request for the next trial suggestion."""

    session_id: str
    previous_results: list[TrialResultSubmission] | None = None
    request_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NextTrialResponse:
    """Response with next trial suggestion."""

    suggestion: TrialSuggestion | None
    should_continue: bool
    reason: str | None = None
    stop_reason: str | None = None
    session_status: OptimizationSessionStatus = OptimizationSessionStatus.ACTIVE
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizationFinalizationRequest:
    """Request to finalize an optimization session."""

    session_id: str
    include_full_history: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizationFinalizationResponse:
    """Final results of an optimization session."""

    session_id: str
    best_config: dict[str, Any]
    best_metrics: dict[str, float]
    total_trials: int
    successful_trials: int
    total_duration: float
    cost_savings: float
    stop_reason: str | None = None
    convergence_history: list[dict[str, Any]] | None = None
    full_history: list[TrialResultSubmission] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# Agent-specific models for Model 2


@dataclass
class AgentSpecification:
    """Specification for an AI agent following Traigent schema."""

    id: str | None = None
    name: str | None = None
    agent_type: str | None = None
    agent_platform: str | None = None
    prompt_template: str | None = None
    model_parameters: dict[str, Any] | None = None
    reasoning: str | None = None
    style: str | None = None
    tone: str | None = None
    format: str | None = None
    persona: str | None = None
    guidelines: str | list[str] | None = None
    response_validation: bool = False
    custom_tools: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    description: str | None = None  # For test compatibility
    version: str | None = None  # For test compatibility

    def __post_init__(self) -> None:
        """Handle default values."""
        if self.id is None:
            self.id = "test-agent"
        if self.name is None:
            self.name = "Test Agent"
        if self.agent_type is None:
            self.agent_type = "test"
        if self.agent_platform is None:
            self.agent_platform = "test"
        if self.prompt_template is None:
            self.prompt_template = "Test prompt"
        if self.model_parameters is None:
            self.model_parameters: dict[str, Any] = {}


@dataclass
class AgentOptimizationRequest:
    """Request to optimize an agent configuration."""

    agent_spec: AgentSpecification | None = None
    dataset: Dataset | None = None
    configuration_space: dict[str, Any] | None = None  # Maps to model_parameters paths
    objectives: list[str] | None = None
    max_trials: int = 10  # Changed default from 50 to 10
    target_cost_reduction: float = 0.65
    user_id: str | None = None
    billing_tier: str = "standard"
    metadata: dict[str, Any] = field(default_factory=dict)
    # Alternative parameter names for test compatibility
    agent_specification: AgentSpecification | None = None
    dataset_path: str | None = None

    def __post_init__(self) -> None:
        """Handle alternative parameter names."""
        if self.agent_specification is not None and self.agent_spec is None:
            self.agent_spec = self.agent_specification
        if self.dataset_path is not None and self.dataset is None:
            # Create a mock dataset for test compatibility
            from traigent.evaluators.base import Dataset, EvaluationExample

            self.dataset = Dataset([EvaluationExample({"input": "test"}, "test")])
        if self.objectives is None:
            self.objectives: list[Any] = []


@dataclass
class AgentOptimizationStatus:
    """Status update for agent optimization."""

    optimization_id: str
    status: OptimizationSessionStatus
    progress: float  # 0.0 to 1.0
    completed_trials: int
    total_trials: int
    current_best_metrics: dict[str, float] | None = None
    estimated_time_remaining: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentExecutionRequest:
    """Request for agent execution."""

    agent_spec: AgentSpecification | None = None
    input_data: dict[str, Any] | None = None
    config_overrides: dict[str, Any] | None = None
    execution_context: dict[str, Any] | None = None
    # Alternative parameter names for test compatibility
    agent_specification: AgentSpecification | None = None
    inputs: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Handle alternative parameter names."""
        if self.agent_specification is not None and self.agent_spec is None:
            self.agent_spec = self.agent_specification
        if self.inputs is not None and self.input_data is None:
            self.input_data = self.inputs
        if self.input_data is None:
            self.input_data: dict[str, Any] = {}


@dataclass
class AgentExecutionResponse:
    """Response from agent execution."""

    output: Any
    duration: float
    tokens_used: int | None = None
    cost: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class AgentOptimizationResponse:
    """Response from agent optimization start."""

    session_id: str
    optimization_id: str
    status: str
    estimated_cost: float | None = None
    estimated_duration: float | None = None
    next_steps: list[str] = field(default_factory=list)
