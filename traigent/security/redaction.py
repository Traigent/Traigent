"""Recursive redaction helpers for public SDK result surfaces."""

from __future__ import annotations

import re
import reprlib
from collections.abc import Iterator, Mapping
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from datetime import datetime
from enum import Enum
from itertools import islice
from typing import Any, overload

from traigent.utils.api_key_formats import API_KEY_LENGTHS

# The lookbehind keeps matching linear. It also stops a match from starting right
# after another one, so one match takes every address joined to the first.
_EMAIL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]{1,255}\.[A-Za-z]{2,}\b"
    r"(?:[A-Za-z0-9._%+-]*@[A-Za-z0-9.-]{1,255}\.[A-Za-z]{2,}\b)*"
)
_SSN_PATTERN = re.compile(r"\b\d{3}[- ]?\d{2}[- ]?\d{4}\b")
_CREDIT_CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
# ``sk-`` is how real keys start, so words after it are masked too. Every other
# generic prefix is also how ordinary names start (``api_response_latency``), so
# those are masked only with a key shape (:func:`_has_key_shape`).
_KEY_BODY = r"[A-Za-z0-9][A-Za-z0-9._-]{10,}"
_GENERIC_PREFIX = r"(?:sk_|pk[-_]|ak[-_]|rk[-_]|api[-_])"
_GENERIC_KEY_PARTS = rf"({_GENERIC_PREFIX})({_KEY_BODY})\b"
_SK_KEY_PATTERN = re.compile(r"\bsk-" + _KEY_BODY + r"\b")
_GENERIC_KEY_PATTERN = re.compile(r"\b" + _GENERIC_KEY_PARTS)
# An unbroken run of 12 or more characters holding a digit, and for the second
# pattern a letter too.
_DIGIT_SEGMENT = re.compile(r"(?<![A-Za-z0-9])(?=[A-Za-z0-9]{12})(?=[A-Za-z]*[0-9])")
_KEY_SEGMENT = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9]{12})(?=[0-9]*[A-Za-z])(?=[A-Za-z]*[0-9])"
)
# Keys with a vendor prefix of their own whose body may hold "_" or "-".
_PREFIXED_KEY_BODY = r"[srp]k_(?:live|test)_[A-Za-z0-9._-]{6,}\b"
_BEARER_TOKEN_PATTERN = re.compile(
    r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}\b", re.IGNORECASE
)

# Well-known credential shapes, each written from the vendor's published token
# format (GitHub token-format announcement and fine-grained PAT docs; AWS IAM
# unique-identifier prefixes; Slack token types; Google Cloud API-key format;
# Stripe API-key docs; Anthropic API-key docs; RFC 7519/7515 compact JWTs;
# RFC 7468 PEM). The trailing lookahead stands in for \b so a key ending in
# "-" or "_" is still bounded.
_TOKEN_END = r"(?![A-Za-z0-9_-])"
_PEM_PRIVATE_KEY_PATTERN = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    r"[\s\S]*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|\Z)"
)


class _JwtPattern:
    """``header.payload.signature`` with an ``eyJ`` header, found in linear time.

    A regex that tries every ``eyJ`` rescans the rest of a long dotless run from
    each one. This one matches each run once and looks for the header inside it.
    """

    _RUNS = re.compile(
        r"(?<![A-Za-z0-9_-])([A-Za-z0-9_-]++)"
        r"(?=(\.[A-Za-z0-9_-]{5,}+\.[A-Za-z0-9_-]{5,}+))"
    )

    def __init__(self, boundary: str) -> None:
        self._header = re.compile(boundary + "eyJ")

    def _spans(self, value: str) -> Iterator[tuple[int, int]]:
        end = 0
        for match in self._RUNS.finditer(value):
            header = self._header.search(match[1])
            if header is None or len(match[1]) - header.start() < 8:
                continue
            start = match.start() + header.start()
            if start >= end:
                end = match.end(2)
                yield start, end

    def search(self, value: str) -> bool:
        return next(self._spans(value), None) is not None

    def sub(self, replacement: str, value: str) -> str:
        parts: list[str] = []
        done = 0
        for start, end in self._spans(value):
            parts += (value[done:start], replacement)
            done = end
        return "".join(parts) + value[done:]


_JWT_PATTERN = _JwtPattern(r"(?<![A-Za-z0-9_])")
_VENDOR_TOKEN_BODY = (
    r"(?:"
    r"gh[pousr]_[A-Za-z0-9]{36,255}"  # GitHub classic / OAuth / user / server / refresh
    r"|github_pat_[A-Za-z0-9_]{22,255}"  # GitHub fine-grained PAT
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}"  # AWS access key id (long-term / temporary)
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"  # Slack
    r"|AIza[A-Za-z0-9_-]{35}"  # Google API key
    r"|[sr]k_live_[A-Za-z0-9]{10,}"  # Stripe secret / restricted live key
    r"|sk-ant-[A-Za-z0-9_-]{10,}"  # Anthropic
    r")" + _TOKEN_END
)
_VENDOR_TOKEN_PATTERN = re.compile(r"(?<![A-Za-z0-9_-])" + _VENDOR_TOKEN_BODY)
# Embedded variants: a credential glued to an identifier by "_" or "-"
# (``sess_AKIA...``) is still a credential. Only credential shapes are matched
# here - never the PII heuristics (SSN, card) - so numeric ids are untouched.
_EMBEDDED_BOUNDARY = r"(?<![A-Za-z0-9])"
_EMBEDDED_CREDENTIAL_PATTERNS = (
    _PEM_PRIVATE_KEY_PATTERN,
    _JwtPattern(r"(?<![A-Za-z0-9])"),
    re.compile(_EMBEDDED_BOUNDARY + _VENDOR_TOKEN_BODY),
    re.compile(_EMBEDDED_BOUNDARY + _PREFIXED_KEY_BODY),
    re.compile(_EMBEDDED_BOUNDARY + r"sk-" + _KEY_BODY + r"\b"),
    _BEARER_TOKEN_PATTERN,
)
_EMBEDDED_GENERIC_KEY_PATTERN = re.compile(_EMBEDDED_BOUNDARY + _GENERIC_KEY_PARTS)


_REDACTED_API_KEY = "[REDACTED:api_key]"
_PREFIXED_KEY_PATTERN = re.compile(r"\b" + _PREFIXED_KEY_BODY)


# One part of an ordinary name: a word with at most four digits after it
# (``sha256``, ``gpt4``, ``k8s``, ``Retry``), or a number.
_NAME_PART = re.compile(r"(?:[A-Z]?[a-z]+[0-9]{0,4}s?|[A-Z]{1,5}|[0-9]+)\Z")
_NAME_SEPARATOR = re.compile(r"[._-]+")
_KEY_BODY_PATTERN = re.compile(_KEY_BODY)
#: A body with no separator this long is not one word.
_UNBROKEN_KEY_LENGTH = 16


def _reads_as_name(body: str) -> bool:
    parts = [part for part in _NAME_SEPARATOR.split(body) if part]
    if len(parts) == 1 and len(parts[0]) >= _UNBROKEN_KEY_LENGTH:
        return False
    return all(_NAME_PART.match(part) for part in parts)


def has_key_shape(prefix: str, body: str) -> bool:
    """True when ``body``, the text after a generic key ``prefix``, looks like a key.

    A run of 12 or more holding a digit is a key; ``_`` also joins the words of
    ordinary names (``api_run_20261228093000``), so that form needs a letter in
    the run too. Otherwise a body of 11 or more characters is a key unless it
    reads as a name: parts split at ``.``, ``_`` and ``-`` that are each a word
    or a number, and not a single part of 16 or more.
    """
    segment = _DIGIT_SEGMENT if prefix.endswith("-") else _KEY_SEGMENT
    if segment.search(body) is not None:
        return True
    return _KEY_BODY_PATTERN.fullmatch(body) is not None and not _reads_as_name(body)


def _mask_shaped_key(match: re.Match[str]) -> str:
    return _REDACTED_API_KEY if has_key_shape(match[1], match[2]) else match[0]


def unique_masked_key(out: Mapping[Any, Any], key: Any) -> Any:
    """``key``, suffixed with a counter when ``out`` already holds it.

    Two names can mask to the same text; neither entry may replace the other.
    """
    if key not in out:
        return key
    count = len(out)
    while f"{key}_{count}" in out:
        count += 1
    return f"{key}_{count}"


# High-precision subset used to decide that bytes must not be stored at all
# (execution snapshots). No generic ``sk-``/``api_``/Bearer heuristics: those
# match ordinary identifiers in source code.
_STORABLE_SECRET_PATTERN = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    r"|(?<![A-Za-z0-9])(?:"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])"  # AWS access key id
    r"|gh[pousr]_[A-Za-z0-9]{36,255}"  # GitHub
    r"|github_pat_[A-Za-z0-9_]{22,255}"  # GitHub fine-grained PAT
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"  # Slack
    r"|AIza[A-Za-z0-9_-]{35}"  # Google API key
    r"|sk-ant-[A-Za-z0-9_-]{10,}"  # Anthropic
    r"|sk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{20,}"  # OpenAI, scoped keys
    r"|sk-[A-Za-z0-9]{32,}"  # OpenAI, legacy keys
    r")"
)
# A credential right after an escaped newline (``"x\\nAKIA..."`` in JSON or in a
# string literal) would otherwise look glued to the letter of the escape.
_ESCAPE_SEQUENCE_PATTERN = re.compile(r"\\(?:u[0-9a-fA-F]{4}|[bfnrt])")


# Traigent's own keys: exact length, and no identifier character on either side.
_TRAIGENT_KEY_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    + "|".join(
        f"{prefix}[A-Za-z0-9_-]{{{length - len(prefix)}}}"
        for prefix, length in API_KEY_LENGTHS.items()
    )
    + r")(?![A-Za-z0-9_-])"
)
# ``://userinfo@``. The userinfo stops at "/", "?" and "#", so an "@" in a path
# or query is not one. Anchored on the literal and bounded, to stay linear; the
# scheme is read just before the match.
_DETECT_URL_USERINFO_PATTERN = re.compile(r"://([^\s/?#@\"'`\\]{1,2048})@")
_URL_SCHEME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*\Z")
#: A name alone before "@" is a user name unless it is this long and mixed.
_URL_TOKEN_MIN_LENGTH = 16


def _is_placeholder(value: str) -> bool:
    """``${TOKEN}``, ``{password}``, ``$PASS``, ``<password>``, ``%s``, ``***``."""
    return (
        not value.strip("*")
        or value.startswith(("$", "%("))
        or value == "%s"
        or any(mark in value for mark in ("{", "}", "<", ">"))
    )


def _is_url_credential(scheme: str, userinfo: str) -> bool:
    user, _, password = userinfo.partition(":")
    if password:
        return not _is_placeholder(password)
    # A token alone (``token@`` or ``token:@``). ssh URLs name a user there (``ssh://git@host``).
    return (
        "ssh" not in scheme.lower()
        and len(user) >= _URL_TOKEN_MIN_LENGTH
        and not _is_placeholder(user)
        and any(c.isdigit() for c in user)
        and any(c.isalpha() for c in user)
    )


def _has_url_credential(text: str) -> bool:
    for match in _DETECT_URL_USERINFO_PATTERN.finditer(text):
        start = match.start()
        scheme = _URL_SCHEME_PATTERN.search(text, max(0, start - 31), start)
        if scheme and _is_url_credential(scheme[0], match[1]):
            return True
    return False


def _holds_secret_text(text: str) -> bool:
    return bool(
        _STORABLE_SECRET_PATTERN.search(text)
        or _TRAIGENT_KEY_PATTERN.search(text)
        or _has_url_credential(text)
    )


def contains_well_known_secret(data: bytes) -> bool:
    """True when ``data`` holds a well-known credential format. Reports nothing else."""
    text = data.decode("latin-1")
    return _holds_secret_text(text) or _holds_secret_text(
        _ESCAPE_SEQUENCE_PATTERN.sub(" ", text)
    )


# ``name=value`` / ``name: value`` credential assignments and URL userinfo.
# Value-shape patterns alone miss low-entropy or vendor-less secrets
# (``password=hunter2``, ``postgres://u:pw@host``, ``Authorization: Basic ...``).  # pragma: allowlist secret
def redact_embedded_credentials(value: str) -> str:
    """Mask credential shapes glued to identifiers (``sess_AKIA...``).

    Complements :func:`redact_sensitive_text`, whose boundaries skip a
    credential preceded by ``_``. Credential shapes only; no PII heuristics.
    """
    for pattern in _EMBEDDED_CREDENTIAL_PATTERNS:
        value = pattern.sub(_REDACTED_API_KEY, value)
    return _EMBEDDED_GENERIC_KEY_PATTERN.sub(_mask_shaped_key, value)


def contains_credential_shape(value: str) -> bool:
    """True when ``value`` contains a credential shape, even inside an identifier.

    Credential-only: unlike :func:`redact_sensitive_text` it does not react to
    PII heuristics (SSN, card, email), so a numeric id is not a credential.
    """
    return any(p.search(value) for p in _EMBEDDED_CREDENTIAL_PATTERNS) or any(
        has_key_shape(m[1], m[2]) for m in _EMBEDDED_GENERIC_KEY_PATTERN.finditer(value)
    )


_COMPACT_TIMESTAMP_PATTERN = re.compile(r"^\d{8}[- ]?\d{6}\Z")
_CREDENTIAL_KEY_REDACTION = "[REDACTED]"

# Canonical, single source of truth for key-*name*-based redaction.
#
# Three sanitizers previously maintained independent keyword lists that had
# drifted out of sync (traigent.cloud.dataset_converter,
# traigent.observability.decorators, traigent.observability.agent_spans): a
# key redacted by one path could pass through unredacted on another. All
# three now consume the sets below. Extend these sets - do not fork a local
# copy - when a new sensitive key pattern is identified.
#
# Two DISTINCT tiers, deliberately not merged into one flat set:
#
# - CREDENTIAL_KEY_FRAGMENTS: key names that denote secrets/credentials
#   (api_key, auth_token, ...). Safe to apply on EVERY sanitizer path — a
#   value stored under such a key is never legitimate telemetry.
# - CONTENT_KEY_FRAGMENTS: key names that denote free-form content fields
#   (prompt, response, output, ...). Only for call sites that must never
#   carry content-shaped fields at all (e.g. agent_spans, which additionally
#   restricts values to numerics). They must NOT be applied to
#   tuned-configuration surfaces: config spaces routinely tune a variable
#   literally named "prompt" (a variant label, not content), and redacting
#   it would blank legitimate portal/trace display of the chosen config.
# M5/A3/B1 (addendum R3): a SINGLE canonical sensitive-root list, identical
# in both SDKs, matched against keys normalized by `_normalize_key_name`
# (lowercased, with EVERY character outside [a-z0-9] stripped entirely -- not
# just "_"/"-"/"." -- so `privateKey`, `private_key`, `private-key`, and
# `private.key` are all the same normalized fragment ("privatekey")). Every
# entry below is ALREADY in that stripped form. Some entries
# (`session_token` -> "sessiontoken", `client_secret` -> "clientsecret") are
# substring-redundant with a shorter root already in the set (`token`,
# `secret`) -- kept anyway because the addendum names them explicitly as
# canonical roots, and an explicit entry survives a future removal of the
# shorter root that would otherwise silently drop coverage.
#
# `auth` is DELIBERATELY NOT in this set: B1 requires it to match as a
# PREFIX of the normalized key only (`authorization`, `authstuff`,
# `authheader`), never as a substring anywhere in the key -- a substring
# match would incorrectly redact a legitimate key like `oauthClient`
# (normalized "oauthclient" contains "auth" but does not start with it).
# See `_AUTH_PREFIX_ROOT` and `is_credential_key_name` below. oauth-shaped
# tokens are still caught by the `token` root.
CREDENTIAL_KEY_FRAGMENTS: frozenset[str] = frozenset(
    {
        "accesskey",
        "apikey",
        "bearer",
        "clientsecret",
        "cookie",
        "credential",
        "creditcard",
        "jwt",
        "passphrase",
        "password",
        "passwd",
        "privatekey",
        "pwd",
        "secret",
        "sessiontoken",
        "token",
    }
)

# B1: `auth` matches as a PREFIX of the normalized key only -- see the
# comment above `CREDENTIAL_KEY_FRAGMENTS`.
_AUTH_PREFIX_ROOT = "auth"

# ADDENDUM R3.1 (captain ruling, TS parity -- TS already masks this): a
# common password field name, but -- unlike every root in
# `CREDENTIAL_KEY_FRAGMENTS` -- NOT a substring root: "pass" is an ordinary
# English word/prefix that appears inside plenty of legitimate, non-secret
# keys (`passenger`, `bypass`, `passthrough`), so substring-matching it the
# way `CREDENTIAL_KEY_FRAGMENTS` matches its own roots would over-redact
# them. Matched by EXACT normalized-key equality only. `passwd`/`password`
# stay covered by their own (substring) roots above.
_EXACT_CREDENTIAL_KEY_NAMES: frozenset[str] = frozenset({"pass", "pw"})

# M5/A3: the ONLY numeric leaves exempt from credential-key-subtree masking.
# `usage.{prompttokens,completiontokens,totaltokens}` (NORMALIZED keys -- see
# `_normalize_key_name`) -- the immediate parent's normalized key must be
# exactly "usage" -- and a bare `maxtokens` model parameter at any
# depth/parent. A `total_tokens`-shaped key that is NOT nested directly under
# `usage` (including one with no parent at all, or one nested inside an
# already credential-flagged subtree such as `api_key`) is NOT exempt: it is
# masked like any other numeric secret. See `_is_approved_numeric_counter_key`
# and `redact_sensitive_data`. These sets hold already-normalized (separator-
# stripped) forms because `_is_approved_numeric_counter_key` compares against
# `_normalize_key_name(key)`, never the raw key.
_APPROVED_USAGE_COUNTER_PARENT = "usage"
_APPROVED_USAGE_COUNTER_KEYS: frozenset[str] = frozenset(
    {"prompttokens", "completiontokens", "totaltokens"}
)
_APPROVED_MODEL_PARAMETER_KEYS: frozenset[str] = frozenset({"maxtokens"})

CONTENT_KEY_FRAGMENTS: frozenset[str] = frozenset(
    {
        "actual",
        "completion",
        "expected",
        "output",
        "prompt",
        "response",
    }
)


_NON_ALPHANUMERIC_PATTERN = re.compile(r"[^a-z0-9]")


def _normalize_key_name(key: str) -> str:
    """B1 (addendum R3): lowercase, then remove EVERY character outside
    [a-z0-9] -- not just "_"/"-"/"." -- so `privateKey`, `private_key`,
    `private-key`, `private.key`, and even `private key` all normalize to
    the same string (`privatekey`) and match the same canonical root."""
    return _NON_ALPHANUMERIC_PATTERN.sub("", key.strip().lower())


def _is_approved_numeric_counter_key(*, parent_key: str | None, key: str) -> bool:
    """True iff `key` (under `parent_key`) is one of M5's approved exemptions.

    Only a numeric LEAF at one of these exact (parent, key) shapes is exempt
    from credential-key numeric masking -- the caller must additionally check
    the value is a non-bool `int`/`float` before treating it as exempt (a
    stray string at one of these paths is still masked, safe-side).
    """
    normalized_key = _normalize_key_name(key)
    if normalized_key in _APPROVED_MODEL_PARAMETER_KEYS:
        return True
    if normalized_key not in _APPROVED_USAGE_COUNTER_KEYS:
        return False
    if parent_key is None:
        return False
    return _normalize_key_name(parent_key) == _APPROVED_USAGE_COUNTER_PARENT


def _is_exempt_numeric_counter(value: Any, *, parent_key: str | None, key: str) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return _is_approved_numeric_counter_key(parent_key=parent_key, key=key)


def is_credential_key_name(key: str) -> bool:
    """Return True when a key name looks credential/secret-like.

    Canonical check backing ALL SDK sanitizers that redact-by-key-name;
    see `CREDENTIAL_KEY_FRAGMENTS`. B1: every root in that set matches as a
    SUBSTRING of the normalized key; `auth` is one exception and matches
    only as a PREFIX (see `_AUTH_PREFIX_ROOT`), so `oauthClient`/
    `oauthAuthorization`/`pre_authorization` are not flagged while
    `authStuff`/`AUTH-STUFF`/`authorization` are. `pass`
    (ADDENDUM R3.1) is the other exception and matches only by EXACT
    normalized-key equality (see `_EXACT_CREDENTIAL_KEY_NAMES`), so
    `passenger`/`bypass` are not flagged while a bare `pass`/`Pass`/`PASS`
    field is.
    """
    normalized = _normalize_key_name(key)
    if normalized in _EXACT_CREDENTIAL_KEY_NAMES:
        return True
    if normalized.startswith(_AUTH_PREFIX_ROOT):
        return True
    return any(fragment in normalized for fragment in CREDENTIAL_KEY_FRAGMENTS)


# Key names that merely CONTAIN the word "token" but carry counts/limits, not
# credentials (``max_tokens``, ``token_count``, ``prompt_tokens``,
# ``first_token_ms``, ``tokenizer``). Removed from the normalized key before the
# credential test, so ``max_tokens`` is harmless while ``accessToken`` and
# ``max_tokens_secret`` are still flagged.
#
# A benign name must be the WHOLE normalized key (``fullmatch``), never a
# substring: ``tokenSecret``, ``api_tokens`` or ``tokenString`` still carry the
# credential word. A bare ``tokens`` is not benign either - only a counted
# qualifier (``max``, ``total``, ...) makes it a count.
_BENIGN_TOKEN_KEY_PATTERN = re.compile(
    r"(?:max|min|total|prompt|completion|input|output|cached|cache|reasoning|"
    r"num|number|estimated|avg|remaining|used|response|exclusive|creation|read|"
    r"write|thinking|audio|image|billable|peragent)+tokens"
    r"(?:by(?:ttl|model|type|tier|provider|day|hour)|used|processed|inrange"
    r"|per(?:second|example|request|minute|trial|call))?"
    r"|tokens(?:used|processed|per(?:second|example|request|minute|trial|call))"
    r"|token(?:count|limit|usage|budget|izer|ize|ization)"
    r"|firsttoken(?:ms)?"
    r"|(?:stop|eos|bos|pad|sep|unk|mask|cls|special|start|end)tokens?(?:ids?)?"
    r"|tokenhealing"
    r"|tokenization\w*"
)


_AUTHOR_WORD_PATTERN = re.compile(r"author(?!iz)")


def is_secret_key_name(key: str) -> bool:
    """Credential-key predicate for log and repr sinks.

    Same canonical roots as :func:`is_credential_key_name` (camelCase, kebab,
    snake and dotted spellings normalize identically: ``apiKey``, ``x-api-key``,
    ``Authorization``, ``accessToken``), minus count-like token names
    (``max_tokens``, ``token_count``) that are never secrets.
    """
    normalized = _normalize_key_name(key)
    if normalized in _EXACT_CREDENTIAL_KEY_NAMES or "authorization" in normalized:
        return True
    # ``auth*`` prefix, but not the English word ``author`` (authorName, authors).
    if normalized.startswith(_AUTH_PREFIX_ROOT) and not _AUTHOR_WORD_PATTERN.match(
        normalized
    ):
        return True
    if _BENIGN_TOKEN_KEY_PATTERN.fullmatch(normalized):
        return False
    return any(fragment in normalized for fragment in CREDENTIAL_KEY_FRAGMENTS)


# Settings whose names hold a credential word.
_SETTING_KEY_PATTERN = re.compile(
    r"auth(?:entication|orization)?(?:mode|type|method|scheme|strategy)"
    r"|tokenizer(?:name|type|model)"
)
#: A bare ``tokens`` list of strings all shorter than this is a list of words.
_SHORT_TOKEN_LENGTH = 8


def _children(item: Any) -> Any:
    """What a built-in container holds, without running code of a subclass."""
    kind = type(item)
    if issubclass(kind, dict):
        return dict.values(item)
    for base in (list, tuple, set, frozenset):
        if issubclass(kind, base):
            return base.__iter__(item)
    return ()


def _string_leaves(value: Any) -> Iterator[Any]:
    """Every string and bytes value beneath ``value``, without recursion."""
    stack, seen = [value], set()
    while stack:
        item = stack.pop()
        if issubclass(type(item), (str, bytes, bytearray)):
            yield item
        elif id(item) not in seen:
            seen.add(id(item))
            stack.extend(_children(item))


def is_setting_key_name(key: str, value: Any) -> bool:
    """True when a credential-looking name holds a setting (``stop_token``)."""
    normalized = _normalize_key_name(key)
    if _BENIGN_TOKEN_KEY_PATTERN.fullmatch(normalized):
        return True
    if _SETTING_KEY_PATTERN.fullmatch(normalized):
        return True
    return normalized == "tokens" and all(
        (str.__len__(leaf) if issubclass(type(leaf), str) else len(leaf))
        < _SHORT_TOKEN_LENGTH
        for leaf in _string_leaves(value)
    )


# A snapshot part is left out only for a name ENDING in the credential itself
# (``openai_api_key``, ``clientSecret``), not for one that only mentions it
# (``password_policy``, ``token_strategy``, ``tokens``).
_NAME_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
_CREDENTIAL_LAST_WORDS = frozenset(
    "apikey accesskey privatekey secret clientsecret password passwd passphrase "
    "token accesstoken authtoken credential credentials".split()
)


def _ends_in_credential(key: str) -> bool:
    words = [word.lower() for word in _NAME_WORD.findall(key)]
    while words and words[-1].isdigit():
        words.pop()
    if not words:
        return False
    return not _CREDENTIAL_LAST_WORDS.isdisjoint((words[-1], "".join(words[-2:])))


def holds_named_credential(value: Any) -> bool:
    """True when a string or bytes, not empty, sits under a credential's name."""
    stack, seen = [value], set()
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if issubclass(type(item), dict):
            for key, child in dict.items(item):
                if (
                    type(key) is str
                    and _ends_in_credential(key)
                    and not is_setting_key_name(key, child)
                    and any(
                        issubclass(type(leaf), str)
                        and str.__len__(leaf)
                        or issubclass(type(leaf), (bytes, bytearray))
                        and len(leaf)
                        for leaf in _string_leaves(child)
                    )
                ):
                    return True
        stack.extend(_children(item))
    return False


def _is_only_token_root(normalized: str) -> bool:
    """True when ``token`` is the single credential root the key matches."""
    if normalized in _EXACT_CREDENTIAL_KEY_NAMES or normalized.startswith(
        _AUTH_PREFIX_ROOT
    ):
        return False
    if "authorization" in normalized:
        return False
    return {f for f in CREDENTIAL_KEY_FRAGMENTS if f in normalized} == {"token"}


def _has_only_numeric_leaves(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, Mapping):
        return all(_has_only_numeric_leaves(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_has_only_numeric_leaves(v) for v in value)
    return False


def is_numeric_token_telemetry(key: str, value: Any) -> bool:
    """True for token-usage telemetry that merely carries ``token`` in its name.

    The key's only credential root is ``token`` (``token_breakdown``, ``tokens``,
    ``api_tokens``) and every leaf beneath it is a non-bool number or ``None``:
    there is no secret string to hide. A singular ``...token`` name (``token``,
    ``access_token``) is a credential even when numeric (``cost_per_token`` is a
    rate), and any string leaf keeps the whole value masked. Unlike the name-only
    vocabulary above, a string under such a key is still masked.
    """
    normalized = _normalize_key_name(key)
    if not _is_only_token_root(normalized):
        return False
    if normalized.endswith("token") and not normalized.endswith("pertoken"):
        return False
    return _has_only_numeric_leaves(value)


def is_content_key_name(key: str) -> bool:
    """Return True when a key name looks like a free-form content field.

    Only for sanitizer paths that must drop content-shaped fields entirely
    (see `CONTENT_KEY_FRAGMENTS` above for why this must not be applied to
    tuned-configuration metadata).
    """
    normalized = _normalize_key_name(key)
    return any(fragment in normalized for fragment in CONTENT_KEY_FRAGMENTS)


def _passes_luhn(digits: str) -> bool:
    """Return True iff the digit string is a valid Luhn checksum (PAN check)."""
    total = 0
    parity = len(digits) % 2
    for i, ch in enumerate(digits):
        n = ord(ch) - 48
        if i % 2 == parity:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _redact_credit_card(match: re.Match[str]) -> str:
    """Redact only digit runs that pass Luhn — avoid false-positives on timestamps."""
    raw = match.group(0)
    normalized = raw.strip(" -")
    if _COMPACT_TIMESTAMP_PATTERN.fullmatch(normalized):
        digits = "".join(ch for ch in normalized if ch.isdigit())
        try:
            datetime.strptime(digits, "%Y%m%d%H%M%S")
            return raw
        except ValueError:
            pass
    digits = "".join(ch for ch in raw if ch.isdigit())
    if 13 <= len(digits) <= 19 and _passes_luhn(digits):
        return "[REDACTED:credit_card]"
    return raw


@overload
def redact_sensitive_text(value: str) -> str: ...


@overload
def redact_sensitive_text(value: None) -> None: ...


def redact_sensitive_text(value: str | None) -> str | None:
    """Redact common PII and credential-like secrets from text."""
    if value is None:
        return None
    redacted = value
    # Credential shapes first: their digit runs must not be chewed by the PII
    # patterns below, and a PEM block spans lines.
    redacted = _PEM_PRIVATE_KEY_PATTERN.sub("[REDACTED:private_key]", redacted)
    redacted = _JWT_PATTERN.sub("[REDACTED:jwt]", redacted)
    redacted = _VENDOR_TOKEN_PATTERN.sub(_REDACTED_API_KEY, redacted)
    redacted = _EMAIL_PATTERN.sub("[REDACTED:email]", redacted)
    redacted = _SSN_PATTERN.sub("[REDACTED:ssn]", redacted)
    redacted = _CREDIT_CARD_CANDIDATE.sub(_redact_credit_card, redacted)
    redacted = _PREFIXED_KEY_PATTERN.sub(_REDACTED_API_KEY, redacted)
    redacted = _SK_KEY_PATTERN.sub(_REDACTED_API_KEY, redacted)
    redacted = _GENERIC_KEY_PATTERN.sub(_mask_shaped_key, redacted)
    redacted = _BEARER_TOKEN_PATTERN.sub("[REDACTED:bearer_token]", redacted)
    redacted = redact_credential_text(redacted)
    return redacted


# A quoted value with no closing quote (a truncated log line, ``password="abc``)
# is secret all the way to the end of the line: the redactor fails closed. A
# JSON string that was itself JSON-encoded writes its quotes as ``\"``; those
# forms come first because the bare-run alternative also starts at a backslash.
# ``b'x'`` / ``rb"x"`` / ``f'x'``: a string prefix belongs to the quoted value.
_PREFIX_CHARS = r"[bBrRuUfF]{1,2}"
_STRING_PREFIX = rf"""(?:{_PREFIX_CHARS}(?=\\{{0,32}}["']))?"""
_PLAIN_STRING_PREFIX = rf"""(?:{_PREFIX_CHARS}(?=["']))?"""
_ESC_DQ = r"""\\{1,32}\""""
_ESC_SQ = r"""\\{1,32}'"""


def _escaped_forms(quote: str) -> str:
    """Quoted forms whose quote characters are written ``\\"`` (JSON-in-JSON)."""
    q = _ESC_DQ if quote == '"' else _ESC_SQ
    other = r"\\{0,31}" + quote
    return (
        # triple, closed then unterminated (secret to the end of the input)
        rf"(?:{q}){{3}}[\s\S]*?(?:{q}){{3}}|(?:{q}){{3}}[\s\S]*"
        # single, closed then unterminated (secret to the end of the line)
        rf"|{q}(?:[^\\\r\n]|\\(?!{other}))*{q}|{q}[^\r\n]*"
    )


_VALUE_PATTERN = (
    r"(?P<value>"
    + _STRING_PREFIX
    + "(?:"
    + r'''"""(?:[^"\\]|\\[\s\S]|"(?!""))*"""|\'\'\'(?:[^\'\\]|\\[\s\S]|\'(?!\'\'))*\'\'\''''
    + r'''|"""[\s\S]*|\'\'\'[\s\S]*'''
    + r"""|"(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*'"""
    + "|"
    + _escaped_forms('"')
    + "|"
    + _escaped_forms("'")
    + r"""|`[^`\r\n]*`|`[^\r\n]*"""
    + r"""|"[^\r\n]*|'[^\r\n]*|[^\s,;&"'})\]]+))"""
)
_KEY_QUOTE = r"""(?:\\{1,32}["']|["'])"""
# Only the key and separator are matched; the value is consumed separately and
# only when the key is secret, so a non-secret value (a URL, a path) is still
# scanned for credentials nested inside it. The key may be wrapped in plain or
# backslash-escaped quotes (``{\"api_key\": \"...\"}``).
_KV_KEY_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.-])(?P<key>"
    + _KEY_QUOTE
    + r"?[A-Za-z][A-Za-z0-9_.-]{1,63}"
    + _KEY_QUOTE
    + r"?)(?P<sep>\s*(?:=>|==|:=|->|[=:])\s*)"
)
_VALUE_RE = re.compile(_VALUE_PATTERN)
# ``--password hunter2`` / ``-token abc`` CLI forms. Like the key=value path,
# only the flag and separator are matched and the value is consumed only for a
# secret flag, so a non-secret flag's (possibly unterminated) quoted value never
# hides a later secret flag.
_CLI_KEY_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_-])(?P<key>--?[A-Za-z][A-Za-z0-9_-]{1,63})(?P<sep>[ \t=]+)"
)
_CLI_VALUE_RE = re.compile(
    r"(?P<value>"
    + _PLAIN_STRING_PREFIX
    + r"""(?:"(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*'"""
    r"""|"[^\r\n]*|'[^\r\n]*|[^\s\-"'][^\s]*))"""
)
_QUERY_PARAM_PATTERN = re.compile(
    r"(?P<pre>[?&;])(?P<key>[A-Za-z][A-Za-z0-9_.-]{0,63})=(?P<value>[\"']?[^&\s#\"']*)"
)
# ``curl -u user:pass`` / ``--user user:pass``: the secret is the part after the
# first colon of the (possibly quoted) argument.
_BASIC_AUTH_FLAG_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_-])(?P<flag>(?:-u|--user|--proxy-user)(?:[ \t=]+|(?=[A-Za-z])))"
    r"""(?P<quote>["']?)(?P<user>[^\s:"']{0,256}):(?P<pw>[^\s"']+)"""
)
# ``[("Authorization", "Bearer x")]`` / ``[["api_key", "x"]]``: a name/value
# pair written as a two-item sequence instead of ``name=value``.
_PAIR_PATTERN = re.compile(
    r"""(?P<head>[(\[]\s*(?P<key>["'][A-Za-z][A-Za-z0-9_.-]{1,63}["'])\s*,\s*)"""
    r"""(?P<vp>"""
    + _PLAIN_STRING_PREFIX
    + r""")(?P<value>"(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*')"""
)
_GROUP_SCAN_LIMIT = 4096
_CALL_NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,127}(?=\()")
_GROUP_OPEN = "([{"
_GROUP_CLOSE = ")]}"


def _group_end(text: str, start: int) -> int:
    """End of the bracketed group opening at ``start``; the line end if unbalanced."""
    depth = 0
    quote = ""
    limit = min(len(text), start + _GROUP_SCAN_LIMIT)
    i = start
    while i < limit:
        ch = text[i]
        if ch in "\r\n":
            break
        if quote:
            if ch == "\\":
                i += 1
            elif ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch in _GROUP_OPEN:
            depth += 1
        elif ch in _GROUP_CLOSE:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    end = start
    while end < len(text) and text[end] not in "\r\n":
        end += 1
    return end


def _redact_basic_auth_match(m: re.Match[str]) -> str:
    if _REDACTED_WHOLE_PATTERN.fullmatch(m.group("pw")):
        return m.group(0)
    return (
        f"{m.group('flag')}{m.group('quote')}{m.group('user')}:"
        f"{_CREDENTIAL_KEY_REDACTION}"
    )


def _redact_pair_match(m: re.Match[str]) -> str:
    key = m.group("key")[1:-1]
    value = m.group("value")
    if not is_secret_key_name(key) or _REDACTED_WHOLE_PATTERN.fullmatch(value[1:-1]):
        return m.group(0)
    return (
        f"{m.group('head')}{m.group('vp')}{value[0]}"
        f"{_CREDENTIAL_KEY_REDACTION}{value[0]}"
    )


# ``Authorization: <scheme> <credentials>``: every space-separated word up to
# a delimiter (Bearer, Negotiate Kerberos, AWS4-HMAC-SHA256, custom) is part of
# the masked value. Only the name and separator are matched here; the value is read
# by ``_auth_value_end``. The value may start on a later line (an obs-fold or a
# YAML block) only when that line is indented MORE than the key's line
# (``_redact_auth_headers`` checks it) or opens with a scheme word:
# ``Authorization:\nINFO next line`` and a sibling key at the key's own indent
# (``  Content-Type: json``) are left alone, while ``Authorization:\n  <token>``
# is masked. Fail-closed by design: an indented prose or traceback line right
# after a bare ``Authorization:`` (``Authorization:\n    File "x.py"``) and a
# line that starts with a scheme word (``Authorization:\nToken refresh failed``)
# are masked too.
# A newline is ``\r\n``, ``\r`` or ``\n`` (never ``\r`` + ``\n`` as two).
_NL = r"(?:\r\n|\r(?!\n)|\n)"
# Words that open an ``Authorization`` value on a line of their own: the IANA
# HTTP authentication scheme registry plus vendor schemes in common use.
_AUTH_SCHEMES = (
    r"(?i:basic|bearer|digest|negotiate|ntlm|token|kerberos|hoba|mutual|vapid"
    r"|dpop|oauth|gnap|privatetoken|concealed|scram-sha-1|scram-sha-256"
    r"|aws4-hmac-sha256|apikey|ssws|sharedkey|key|bot)"
)
# Blank (whitespace-only) lines may come between the name, the separator, a
# scheme word and the value; at most 64 of them are skipped everywhere. Residual
# (accepted): a value after more than 64 blank lines is not read.
_AUTH_CONTINUATION = (
    r"(?:"
    + _NL
    + r"[ \t]*(?="
    + _NL
    + r")){0,64}"
    + _NL
    + r"(?:[ \t]+|(?="
    + _AUTH_SCHEMES
    + r"(?:[ \t]+\S|(?:[ \t]*"
    + _NL
    + r"){1,65}[ \t]+\S)))"
)
# YAML node properties and block-scalar headers between the separator and an
# indented value: ``|``, ``>-``, ``|2-``, ``!!str``, ``&anchor``.
# Each item is atomic: ``[!&]\S*`` can split a run of ``!`` in many ways, and a
# failed continuation would otherwise retry every split (polynomial time).
# The property text is bounded (128), so a long run of properties stays linear.
_AUTH_YAML_HEADER = (
    r"(?:(?:(?>[|>][-+0-9]{0,2}|[!&]\S{0,128})[ \t]*){1,4}(?:\#[^\r\n]*)?)?"
)
# The look-behind (not ``\b``) lets ``HTTP_AUTHORIZATION=`` match.
_AUTH_HEADER_START = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?P<name>authorization|proxy-authorization)"
    r"""(?P<sep>(?:\\{1,32}["']|["'])?[ \t]*(?:""" + _NL + r"[ \t]*){0,64}"
    r"(?:=>|==|:=|->|[=:])[ \t]*"
    r"(?:" + _AUTH_YAML_HEADER + _AUTH_CONTINUATION + r")?)"
)
# ``Authorization:`` ending its line: the header path owns what follows.
_AUTH_VALUE_ON_NEXT_LINE = re.compile(r"(?:=>|==|:=|->|[=:])[ \t]*[\r\n]")
_AUTH_QUOTED = r"""(?:"(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*')"""
# Unquoted credentials: a run up to a delimiter, where a quoted piece may start
# the run or follow an ``=`` (``Digest username="u", response="r"``).
_AUTH_UNIT = r"""(?:[^\s,;"'}\\=]|\\(?!["'])|=""" + _AUTH_QUOTED + "?)"
_AUTH_TOKEN = r"(?:" + _AUTH_QUOTED + _AUTH_UNIT + r"*|" + _AUTH_UNIT + r"+)"
_AUTH_UNQUOTED_RE = re.compile(
    r"(?:" + _AUTH_SCHEMES + r"(?:[ \t]*" + _NL + r"){1,65}[ \t]+)?"
    r"(?:"
    + _AUTH_TOKEN
    + r"[ \t]+)*"
    + _AUTH_TOKEN
    + r"(?:[ \t]*,[ \t]*[A-Za-z][\w.-]*=(?:"
    + _AUTH_TOKEN
    + r")?)*"
)
# URL userinfo (``scheme://user:password@host``). The user part never crosses a  # pragma: allowlist secret
# path, query, fragment, quote, bracket, list delimiter or whitespace
# (``?#"'<>,;``) and holds no ``@`` unless it is an e-mail address
# (``me@corp.com:pw@host``; ``bob@host:abc@y`` and ``git@github.com:org/repo@v1``
# are not userinfo). The password is read in two passes, so the real host stays
# readable: pass 1 stops at ``? # ; ,`` and ends at an ``@``
# (``https://u:pw@host?next=me@example.com`` keeps ``host``); only when pass 1  # pragma: allowlist secret
# finds no ``@`` does pass 2 let the password hold raw ``? # ; ,``
# (``u:p#ss@host``). Within a pass the password is either a run without ``/``
# that may hold raw ``@`` signs and ends at the LAST ``@`` before the path
# (``user:p@ss@host``; the run is atomic, so a later guard never settles for an
# earlier ``@``), or a run without ``@`` that may hold ``/`` and ends at the
# first ``@`` (``user:pa/ss@host``). An e-mail user takes the first shape only.
# Residuals (accepted, each listed in the CHANGELOG): a password holding a raw
# ``@`` before a ``/`` that reads as a valid authority (``user:a@b/c@host`` is
# cut at the first ``@``), a password holding a quote, ``<``, ``>`` or
# whitespace, and an e-mail user whose password holds ``/`` (``me@corp.com:a/b@h``).
# ``host:8080/path/@x`` is a port and a path, not a password: a colon followed by
# 1-5 digits and then ``/``, whitespace or the end is never a password start
# (residual: a 1-5 digit password followed by ``/``); digits followed by
# ``? # , ;`` start a password only when an ``@`` follows with no ``/ = & : ? # , ;``
# before it (``u:12#Secret@host`` is masked, ``host:8080?e=a@b`` and
# ``redis://a:1,redis://b:2@h`` keep their hosts; residual: ``u:12#a=b@host``). A userinfo without a colon is a username; it is masked only
# when 16 or more characters long (a token used as the username,
# ``https://TOKEN@host``) so ``https://git@host`` stays readable (residual: a
# shorter token). Quoted userinfo is not read.
_URL_STOP = r"""\s?#"'<>,;"""
# Pass 2 lets the password hold raw ``? # ; ,``: only whitespace, quotes and
# angle brackets end it.
_URL_PW_STOP = r"""\s"'<>"""


def _url_pw_end(stop: str) -> str:
    """The ``@`` that ends a password, unless it opens an empty host.

    ``user:a@/b@host`` (an ``@`` straight before ``/ ? # ; ,`` with another ``@``
    after it) reads as a password holding ``@/``: the shape fails outright and
    the greedy pass-2 shape takes the last ``@``.
    """
    return r"(?=@(?![/?#;,][^@" + stop + r"]*@))"


def _url_last_at_run(stop: str) -> str:
    """Atomic run without ``/`` that consumes an ``@`` only if another follows."""
    return (
        r"(?>(?:[^/@"
        + stop
        + r"]|@(?=[^/"
        + stop
        + r"]{0,2048}@)){1,2048})"
        + _url_pw_end(stop)
    )


def _url_last_at_run_bare(stop: str) -> str:
    """Like ``_url_last_at_run`` without the empty-host guard."""
    return r"(?>(?:[^/@" + stop + r"]|@(?=[^/" + stop + r"]{0,2048}@)){1,2048})(?=@)"


_URL_PW_RUN_1 = _url_last_at_run(_URL_STOP)
# Pass 2 ends at the first ``@`` whose text up to the next ``/ ? #`` holds no
# further ``@`` (the host), so ``u:p#ss@host?e=a@b`` keeps ``host``; ``@``
# straight before ``/ ? # ;`` is an empty host and never the end.
_URL_PW_RUN_2 = (
    r"(?:[^/@" + _URL_PW_STOP + r"]|@(?=[^/" + _URL_PW_STOP + r"]{0,2048}@)){1,2048}?"
    r"(?=@(?![/?#;,][^@" + _URL_PW_STOP + r"]*@)(?!(?:[^@/?#" + _URL_PW_STOP + r"]*)@))"
)
# An e-mail user has no ``/``-holding shape to fall back to, so as a last resort
# it takes the run up to the last ``@`` even when an empty host follows it.
_URL_PW_RUN_BARE = (
    _url_last_at_run_bare(_URL_PW_STOP) + r"|" + _url_last_at_run_bare(_URL_STOP)
)
_URL_PW_PASS_1 = (
    r"(?:"
    + _URL_PW_RUN_1
    + r"|(?:[^@"
    + _URL_STOP
    + r"]){1,2048}(?=@(?![/?#;,][^@"
    + _URL_STOP
    + r"]*@)(?!(?:[^@/?#"
    + _URL_STOP
    + r"]*|/[^@?#"
    + _URL_STOP
    + r"]*)@)))"
)
_URL_PW_PASS_2 = (
    r"(?:"
    + _URL_PW_RUN_2
    # ``/`` in the password: ends at the first ``@`` unless the text after it
    # still holds another ``@`` before the path (that one is the real boundary).
    + r"|(?:[^@"
    + _URL_PW_STOP
    + r"]){1,2048}(?=@(?![/?#;,][^@"
    + _URL_PW_STOP
    + r"]*@)(?!(?:[^@/?#"
    + _URL_PW_STOP
    + r"]*|/[^@?#"
    + _URL_PW_STOP
    + r"]*)@))"
    # Both ``/`` and ``@`` in the password: ends at the first ``@`` whose text up
    # to the next ``/ ? #`` holds no further ``@`` (the host); the last ``@`` always
    # qualifies, so no greedy fallback is needed.
    + r"|(?:[^"
    + _URL_PW_STOP
    + r"]){1,2048}?(?=@(?![/?#;,][^@"
    + _URL_PW_STOP
    + r"]*@)(?!(?:[^@/?#"
    + _URL_PW_STOP
    + r"]*|/[^@?#"
    + _URL_PW_STOP
    + r"]*)@))"
    r")"
)
_URL_PORT_GUARD = r"(?!\d{1,5}(?:[/\s]|$|[?#,;](?![^\s@/=&:?#,;]*@)))"
# A port followed by a list separator and the next URL is a host list, not a
# password: ``redis://a:1,redis://b:2@h`` (``,`` / ``;`` + ``scheme://``), and for
# ``| & = \\`` only when that next URL has its own ``user:`` before the ``@``
# (``redis://a:1|redis://b:2@h``), so ``https://u:1|x://S@host`` stays a password.
# Checked at the password START only, bounded, once per attempt (a per-character
# guard was quadratic).
_URL_PORT_LIST_GUARD = (
    r"(?!\d{1,5}(?:[,;][A-Za-z][A-Za-z0-9+.-]{0,31}://"
    r"|[|&=\\][A-Za-z][A-Za-z0-9+.-]{0,31}://[^\s@/?#:]{0,64}:))"
)
_URL_EMAIL_USER = (
    r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){1,8}"
)
_URL_USERINFO_PATTERN = re.compile(
    r"(?<![A-Za-z0-9+.-])(?P<scheme>[A-Za-z][A-Za-z0-9+.-]{0,31}://)(?:"
    r"[^/:@"
    + _URL_STOP
    + r"]{0,256}:[ \t]{0,8}"
    + _URL_PORT_GUARD
    + _URL_PORT_LIST_GUARD
    + r"(?:"
    + _URL_PW_PASS_1
    + r"|"
    + _URL_PW_PASS_2
    + r")"
    r"|"
    + _URL_EMAIL_USER
    + r":[ \t]{0,8}"
    + _URL_PORT_GUARD
    + r"(?:"
    + _URL_PW_RUN_1
    + r"|"
    + _URL_PW_RUN_2
    + r"|"
    + _URL_PW_RUN_BARE
    + r")"
    r"|[^/:@" + _URL_STOP + r"]{16,256}"
    r")@"
)


# Values after a secret-named key that are diagnostics or placeholders, not
# secrets ("invalid password: expired", "api_key: <your key>"). Anything else is
# masked: the redactor fails closed.
_NON_SECRET_VALUES = frozenset(
    "required missing invalid expired none null empty unset provide set true "
    "false not is was must cannot rejected denied".split()
)
# Filler words that may follow a diagnostic word ("api_key: provide one").
_DIAGNOSTIC_TAIL_PATTERN = re.compile(
    r"(?:[ \t]+(?:a|an|the|one|it|here|again|value|key|token|secret|password))*"
    r"[ \t]*(?=$|[\r\n.,;:)\]\"'(])",
    re.MULTILINE,
)
# Only an argument-less call that is the WHOLE value (``self._get_token()``).
_CALL_EXPRESSION_PATTERN = re.compile(r"[\w.]+\(\)")
# Placeholders: a bare ``<...>`` is ambiguous, so it is accepted only when it
# contains a space or is a known placeholder word. All must end at a value
# boundary, so ``${a}secret`` or ``{{x}}real`` are still masked.
_PLACEHOLDER_PATTERN = re.compile(
    r"(?i:<(?:[^<>\s]*\s[^<>\r\n]{0,80}|redacted|token|api[-_]?key|key|secret|"
    r"password|value|your[-_\w]*)>)"
    r"|\$\{[^}\s]{1,80}\}|\{\{[^}\s]{1,80}\}\}|[*\u2026]+|\.{3,}"
)
_AFTER_PLACEHOLDER_PATTERN = re.compile(r"(?![^\s,;)\]}\"'])")
# An exemption (diagnostic word, placeholder, call, existing mask) holds only when it
# ENDS the value: closers and sentence punctuation may follow it, but then the value
# must end (end of text, whitespace or ``, ; & " '``). ``none)TAIL`` is not a
# diagnostic word, it is a value. By contract ``, ; & " '`` and Unicode whitespace end
# a value for every value kind, masked or exempt: what follows is another field.
_EXEMPT_END_PATTERN = re.compile(r"(?>[)\]}.!?:]*)(?=[\s,;&\"']|\Z)")
_OPAQUE_RUN_PATTERN = re.compile(r"[^\s,;&\"']+")
# A value this redactor already wrote. Trusted only when it is the WHOLE value:
# ``[REDACTED]hunter2`` is a placeholder with a secret glued on, not a mask.
_REDACTED_MARKER = r"\[REDACTED(?::[A-Za-z0-9_]+)?\]"
_REDACTED_VALUE_PATTERN = re.compile(
    r"""(?P<q>["']?)""" + _REDACTED_MARKER + r"""(?P=q)(?![^\s,;&)\]}"'])"""
)
_REDACTED_WHOLE_PATTERN = re.compile(_REDACTED_MARKER)
_REDACTED_MARKER_START = re.compile(r"[\"']?" + _REDACTED_MARKER)
_VALUE_BOUNDARY_PATTERN = re.compile(r"""(?![^\s,;&)\]}"'])""")


_LINE_SEGMENT_PATTERN = re.compile(r"[^\r\n,;]+")


_STARTS_QUOTED_PATTERN = re.compile(r"""[bBrRuUfF]{0,2}(?:\\{0,32}["']|`)""")


def _starts_quoted(value: str) -> bool:
    return _STARTS_QUOTED_PATTERN.match(value) is not None


def _exempt_end_ok(text: str, end: int) -> bool:
    """True when an exempt value ending at ``end`` really ends there (see above)."""
    return _EXEMPT_END_PATTERN.match(text, end) is not None


def _is_call_value(text: str, start: int) -> bool:
    call = _CALL_EXPRESSION_PATTERN.match(text, start)
    return (
        call is not None
        and bool(_AFTER_PLACEHOLDER_PATTERN.match(text, call.end()))
        and _exempt_end_ok(text, call.end())
    )


def _is_diagnostic_word(value: str) -> bool:
    return value.rstrip(".!?,").lower() in _NON_SECRET_VALUES


def _is_auth_header_key(text: str, m: re.Match[str]) -> bool:
    """True when the key ends in a name ``_AUTH_HEADER_START`` matches there."""
    raw = m.group("key")
    start = m.start("key") + len(raw.rstrip("\\\"'")) - len("authorization")
    return (
        start >= 0
        and text[start : start + 13].lower() == "authorization"
        and _AUTH_HEADER_START.match(text, start) is not None
    )


_AUTH_KV_YAML_HEADER = re.compile(
    r"(?=[|>!&])" + _AUTH_YAML_HEADER + _AUTH_CONTINUATION
)
# A block-scalar header (``|``, ``>-``, ``|2``, optionally after ``!!str`` / ``&a``
# and before a ``# comment``) that ends its line: the value is the lines below it.
_BLOCK_SCALAR_HEADER = re.compile(
    r"(?:(?>[!&]\S{0,128})[ \t]+){0,4}[|>][-+0-9]{0,2}[ \t]*(?:\#[^\r\n]*)?(?="
    + _NL
    + r"|\\[nr]|\Z)"
)
# ``!tag`` / ``&anchor`` properties followed by a value on the same line.
_TAG_THEN_VALUE = re.compile(r"(?:(?>[!&]\S{0,128})[ \t]+){1,4}(?=\S)")
_NL_PATTERN = re.compile(_NL)
_LINE_PATTERN = re.compile(r"[^\r\n]*")
_INDENT_PATTERN = re.compile(r"[ \t]*")
_LINE_REST_BLANK = re.compile(r"[ \t]*(?=[\r\n]|\Z)")


def _deeper_lines_end(text: str, newline: int, key_indent: int) -> int | None:
    """End of the last line after ``newline`` indented deeper than ``key_indent``.

    Blank lines between deeper lines belong to the value; the first non-blank line
    at ``key_indent`` or shallower (a sibling key) ends it. None when no line
    qualifies.
    """
    end = None
    pos = newline
    while True:
        nl = _NL_PATTERN.match(text, pos)
        if nl is None:
            return end
        line_end = _LINE_PATTERN.match(text, nl.end()).end()  # type: ignore[union-attr]
        indent_end = _INDENT_PATTERN.match(text, nl.end()).end()  # type: ignore[union-attr]
        if indent_end < line_end:  # not blank
            if indent_end - nl.end() <= key_indent:
                return end
            end = line_end
        pos = line_end


# A JSON-escaped line break (the two characters ``\\n``) inside a string value.
_ESCAPED_NL_PATTERN = re.compile(r"\\[nr]")
_ESCAPED_INDENT_PATTERN = re.compile(r"(?:[ \t]|\\t)*")
_ESCAPED_LINE_PATTERN = re.compile(r"(?:[^\\\"\r\n]|\\[^nr\r\n])*")


def _escaped_deeper_lines_end(text: str, pos: int, key_indent: int) -> int | None:
    """``_deeper_lines_end`` for a block scalar inside a JSON string (``\\n`` breaks).

    ``{"h": "api_key: |\\n  S\\n  S2"}``: the lines end at the next escaped break, a
    quote or a real line break, so one pass over the text is enough.
    """
    end = None
    while True:
        nl = _ESCAPED_NL_PATTERN.match(text, pos)
        if nl is None:
            return end
        line_end = _ESCAPED_LINE_PATTERN.match(text, nl.end()).end()  # type: ignore[union-attr]
        indent = _ESCAPED_INDENT_PATTERN.match(text, nl.end())
        indent_end = indent.end()  # type: ignore[union-attr]
        if indent_end < line_end:
            width = indent_end - nl.end() - indent.group().count("\\t")  # type: ignore[union-attr]
            if width <= key_indent:
                return end
            end = line_end
        pos = line_end


# Every ``"`` that is not escaped, read left to right: a backslash escapes the next
# character, so a quote is unescaped when an even number of backslashes precedes it.
_UNESCAPED_QUOTES = re.compile(r'(?:[^"\\]*+(?:\\.[^"\\]*+)*+")*', re.DOTALL)


def _after_last_open_quote(text: str, low: int, key_start: int) -> int:
    """Offset just past the last unescaped ``"`` in ``[low, key_start)``, else ``low``.

    A JSON string cannot hold a bare quote, so an escaped break before that quote
    belongs to an earlier string, never to the string the key sits in. One scan of
    the window, so a window full of escaped quotes costs a pass, not a step per quote.
    """
    scan = _UNESCAPED_QUOTES.match(text, low, key_start)
    assert scan is not None  # the pattern can match the empty string
    return scan.end()


def _escaped_line_indent(text: str, key_start: int) -> int:
    """Indent of the key's line, where an escaped ``\\n`` also starts a line.

    The indent is read after the last escaped break before the key; when none
    precedes the key (a pretty-printed JSON string whose key opens the string, or
    a break beyond the look-back window) it is 0, which only makes more following
    lines count as deeper (fail closed).
    """
    low = max(0, key_start - 4096)
    line_start = max(text.rfind("\n", low, key_start), text.rfind("\r", low, key_start))
    line_start = low if line_start < 0 else line_start + 1
    line_start = _after_last_open_quote(text, line_start, key_start)
    brk = max(
        text.rfind("\\n", line_start, key_start),
        text.rfind("\\r", line_start, key_start),
    )
    if brk < 0:
        return 0
    return _INDENT_PATTERN.match(text, brk + 2).end() - (brk + 2)  # type: ignore[union-attr]


def _extend_over_deeper_lines(text: str, end: int, key_start: int) -> int:
    """Extend a value that ends its line over the deeper lines that follow.

    ``token: Bearer Sa`` + ``  Sb`` is one value. ``key_start`` is where the key's
    line holds the key; the indent is only read when the value ends its line.
    """
    rest = _LINE_REST_BLANK.match(text, end)
    if rest is None:
        return end
    deeper = _deeper_lines_end(text, rest.end(), _key_indent(text, key_start))
    return end if deeper is None else deeper


def _opaque_run_end(text: str, pos: int) -> int | None:
    """End of the opaque run at ``pos``, cut before the next credential-named key.

    ``Bearer S1}token: Bearer S2``: the run stops where ``token:`` starts, so the key
    is read as its own credential instead of being swallowed by the first value.
    None when there is no run, or when a credential-named key starts at ``pos``.
    """
    # The run is read in doubling windows: the cost follows the part read up to the
    # cut (or the run's end), never the whole remaining run on every call.
    window = 256
    at = pos
    while True:
        limit = min(len(text), pos + window)
        run = _OPAQUE_RUN_PATTERN.match(text, pos, limit)
        if run is None:
            return None
        end = run.end()
        while True:
            km = _KV_KEY_PATTERN.search(text, at, end)
            if km is None:
                break
            if is_secret_key_name(km.group("key").strip("\\\"'")):
                return km.start() if km.start() > pos else None
            at = km.end()
        if end < limit or limit == len(text):
            return end
        window *= 2


def _extend_opaque_tail(text: str, start: int, end: int) -> int:
    """Extend ``end`` over the opaque run its last token belongs to.

    ``Bearer ab}S``: the value pattern stops at ``}``, the credential does not.
    """
    cut = max(text.rfind(ch, start, end) for ch in (" ", "\t", "\r", "\n"))
    run_end = _opaque_run_end(text, max(cut + 1, start))
    return end if run_end is None else max(end, run_end)


_MAX_PROPERTY_CHARS = 128
_BARE_PROPERTY = re.compile(r"[!&][^\s,;\"'})\]]{1,129}")


_CLOSERS = frozenset(")]}")


def _closer_led_run_end(text: str, start: int) -> int | None:
    """End of the run for a value that opens with ``)``, ``]`` or ``}`` (``&}S`` too).

    ``password: )SECRET``: a closer is no value, so a run that holds anything else is
    the value. A run of closers alone (``(password: )``) is left readable, and a
    ``,`` / ``;`` / ``&`` after the closer ends the value (the separator contract).
    """
    i = start + 1 if text[start : start + 1] in ("!", "&") else start
    if text[i : i + 1] not in _CLOSERS:
        return None
    end = _opaque_run_end(text, i)
    if end is None or all(ch in _CLOSERS for ch in text[i:end]):
        return None
    return end


def _bare_property_end(
    text: str, m: re.Match[str], start: int, key_start: int
) -> int | None:
    """End of ``key: &anchor`` / ``key: !tag`` that has nothing after the property.

    ``:`` and ``=`` separators only (``password=&S``): the property text is all there
    is of the value on its line, so it is masked with any deeper lines that follow.
    """
    if ":" not in m.group("sep") and "=" not in m.group("sep"):
        return None
    pm = _BARE_PROPERTY.match(text, start)
    if pm is None:
        return _closer_led_run_end(text, start)
    if pm.end() - start > _MAX_PROPERTY_CHARS:
        # An over-long property is not read to its end: mask the rest of the line.
        line = _LINE_PATTERN.match(text, start)
        assert line is not None
        return _extend_over_deeper_lines(text, line.end(), key_start)
    if _LINE_REST_BLANK.match(text, pm.end()) is None:
        # ``password: &S1}SECRET`` / ``&S1 , SECRET``: more text follows the
        # property on its line, so it is not a bare property and the whole rest
        # of the line (and any deeper lines) is the value. A whole existing mask
        # after the property (``!!str [REDACTED]``) is kept as it is.
        tm = _TAG_THEN_VALUE.match(text, start)
        if tm is not None and _REDACTED_VALUE_PATTERN.match(text, tm.end()):
            return None
        line = _LINE_PATTERN.match(text, pm.end())
        assert line is not None
        return _extend_over_deeper_lines(text, line.end(), key_start)
    return _extend_over_deeper_lines(text, pm.end(), key_start)


def _kv_scheme_or_block_value_end(text: str, m: re.Match[str]) -> int | None:
    """End of a credential value that opens with a scheme word or a YAML header.

    ``proxyAuthorization: Bearer S`` and ``X-Api-Key: Bearer S`` carry the
    scheme word plus its token, which may continue on deeper-indented lines. A
    ``|`` / ``>`` block scalar is masked down to the first line at the key's own
    indent or shallower; ``!!str S`` and ``&anchor S`` mask the value after the
    property. A ``!tag`` / ``&anchor`` header whose value sits on a deeper
    later line is read like the ``Authorization`` header path.
    """
    start = m.end()
    key_start = m.start("key")
    if _AUTH_SCHEME_START.match(text, start) is not None:
        end = _auth_value_end(text, start)
        if end is None:
            return None
        end = _extend_opaque_tail(text, start, end)
        return _extend_header_lines(text, end, key_start)
    bm = _BLOCK_SCALAR_HEADER.match(text, start)
    if bm is not None:
        if _ESCAPED_NL_PATTERN.match(text, bm.end()) is not None:
            deeper = _escaped_deeper_lines_end(
                text, bm.end(), _escaped_line_indent(text, key_start)
            )
        else:
            deeper = _deeper_lines_end(text, bm.end(), _key_indent(text, key_start))
        if deeper is not None:
            return deeper
        if _BLOCK_THEN_SCHEME.match(text, bm.end()) is None:
            return bm.end()
        # No deeper line, but a scheme word opens a later line (``|`` / blank
        # lines / ``Basic S``): the header path below reads that value.
    tm = _TAG_THEN_VALUE.match(text, start)
    if tm is not None and _REDACTED_VALUE_PATTERN.match(text, tm.end()) is None:
        end = _auth_value_end(text, tm.end())
        if end is not None:
            end = _extend_opaque_tail(text, tm.end(), end)
            return _extend_over_deeper_lines(text, end, key_start)
    hm = _AUTH_KV_YAML_HEADER.match(text, start)
    if hm is None:
        return _bare_property_end(text, m, start, key_start)
    if _REDACTED_VALUE_PATTERN.match(text, hm.end()) is not None:
        return None  # the header path already masked it
    value_start = hm.end()
    if _AUTH_SCHEME_START.match(text, value_start) is None and _value_indent(
        text, value_start
    ) <= _line_indent(text, key_start):
        return None
    end = _auth_value_end(text, value_start)
    return None if end is None else _extend_over_deeper_lines(text, end, key_start)


def _redact_kv_text(text: str) -> str:
    out: list[str] = []
    pos = 0
    while True:
        m = _KV_KEY_PATTERN.search(text, pos)
        if m is None:
            out.append(text[pos:])
            return "".join(out)
        key = m.group("key").strip("\\\"'")
        if not is_secret_key_name(key) or (
            # ``Authorization:`` ending its line has no value: never read the
            # next line as one, but only where the header path owns the name
            # (``ProxyAuthorization:`` / ``XAuthorization:`` are plain keys).
            _is_auth_header_key(text, m)
            and _AUTH_VALUE_ON_NEXT_LINE.search(m.group("sep"))
        ):
            out.append(text[pos : m.end()])
            pos = m.end()
            continue
        block_end = _kv_scheme_or_block_value_end(text, m)
        if block_end is not None:
            out.append(text[pos : m.end()])
            out.append(_CREDENTIAL_KEY_REDACTION)
            pos = block_end
            continue
        vm = _VALUE_RE.match(text, m.end())
        if vm is None:
            out.append(text[pos : m.end()])
            pos = m.end()
            continue
        group_start = -1
        if _REDACTED_MARKER_START.match(text, m.end()) is not None:
            pass  # an existing mask; the placeholder rules below handle it
        elif text[m.end()] in "([":
            group_start = m.end()
        else:
            call = _CALL_NAME_PATTERN.match(text, m.end())
            if call is not None and text[call.end() + 1 : call.end() + 2] != ")":
                group_start = call.end()
        if group_start >= 0:
            # ``auth=('user', 'pw')`` / ``auth=HTTPBasicAuth('u', 'pw')``: the
            # whole group is the credential.
            out.append(text[pos : m.end()])
            out.append(_CREDENTIAL_KEY_REDACTION)
            pos = _group_end(text, group_start)
            while pos < len(text) and not _VALUE_BOUNDARY_PATTERN.match(text, pos):
                run_end = _opaque_run_end(text, pos)
                if run_end is None:
                    break
                pos = run_end
            continue
        value = vm.group("value")
        value_end = vm.end()
        placeholder = _PLACEHOLDER_PATTERN.match(text, m.end())
        if placeholder is not None:
            if _AFTER_PLACEHOLDER_PATTERN.match(
                text, placeholder.end()
            ) and _exempt_end_ok(text, placeholder.end()):
                out.append(text[pos : placeholder.end()])
                pos = placeholder.end()
                continue
            # Placeholder glued to more text (``${a}secret``): mask the run.
            # The run is read from the placeholder's end too: ``<your key>)T`` holds a
            # space, so the run from the key's value start stops inside it.
            for run_from in (m.end(), placeholder.end()):
                run_end = _opaque_run_end(text, run_from)
                if run_end is not None:
                    value_end = max(value_end, run_end)
        elif not _starts_quoted(value) and _is_call_value(text, m.end()):
            out.append(text[pos : m.end()])
            pos = m.end()
            continue
        elif not _starts_quoted(value) and _is_diagnostic_word(value):
            if _DIAGNOSTIC_TAIL_PATTERN.match(text, value_end) and _exempt_end_ok(
                text, value_end
            ):
                out.append(text[pos : m.end()])
                pos = m.end()
                continue
            # ``password: not hunter2``: the words after a diagnostic word are
            # not filler, so mask the whole segment.
            seg = _LINE_SEGMENT_PATTERN.match(text, m.end())
            if seg is not None:
                value_end = max(value_end, seg.end())
        redacted_value = _REDACTED_VALUE_PATTERN.match(text, m.end())
        if redacted_value is not None and _exempt_end_ok(text, redacted_value.end()):
            out.append(text[pos : redacted_value.end()])
            pos = redacted_value.end()
            continue
        # The value is the whole opaque run, not the prefix the value pattern
        # matched: ``Pa)ss`` and ``"abc"def`` must not leave a tail behind.
        while value_end < len(text) and not _VALUE_BOUNDARY_PATTERN.match(
            text, value_end
        ):
            run_end = _opaque_run_end(text, value_end)
            if run_end is None:
                break
            value_end = run_end
        if not _starts_quoted(value):
            run_end = _opaque_run_end(text, m.end())
            if run_end is not None:
                value_end = max(value_end, run_end)
        if ":" in m.group("sep") and not _starts_quoted(value):
            # A plain YAML scalar continues on the deeper lines below it.
            value_end = _extend_over_deeper_lines(text, value_end, m.start("key"))
        out.append(text[pos : m.end()])
        out.append(_CREDENTIAL_KEY_REDACTION)
        pos = value_end


def _redact_cli_text(text: str) -> str:
    out: list[str] = []
    pos = 0
    while True:
        m = _CLI_KEY_PATTERN.search(text, pos)
        if m is None:
            out.append(text[pos:])
            return "".join(out)
        out.append(text[pos : m.end()])
        pos = m.end()
        if not is_secret_key_name(m.group("key").lstrip("-")):
            continue
        vm = _CLI_VALUE_RE.match(text, m.end())
        if vm is None or _REDACTED_WHOLE_PATTERN.fullmatch(vm.group("value")):
            continue
        out.append(_CREDENTIAL_KEY_REDACTION)
        pos = vm.end()


def _redact_query_match(m: re.Match[str]) -> str:
    if is_secret_key_name(m.group("key")) and not _REDACTED_WHOLE_PATTERN.fullmatch(
        m.group("value")
    ):
        return f"{m.group('pre')}{m.group('key')}={_CREDENTIAL_KEY_REDACTION}"
    return m.group(0)


def _auth_value_end(text: str, start: int) -> int | None:
    """End of the credentials after an ``Authorization`` separator, if any."""
    if _starts_quoted(text[start : start + 40]):
        vm = _VALUE_RE.match(text, start)
        if vm is None:
            return None
        end = vm.end()
        while end < len(text) and not _VALUE_BOUNDARY_PATTERN.match(text, end):
            run_end = _opaque_run_end(text, end)
            if run_end is None:
                break
            end = run_end
        return end
    um = _AUTH_UNQUOTED_RE.match(text, start)
    return None if um is None else um.end()


_AUTH_SCHEME_START = re.compile(_AUTH_SCHEMES + r"(?:[ \t]|" + _NL + r")")
# Blank lines, then a line that opens with a scheme word: ``|`` + ``\n\nBasic S``.
_BLOCK_THEN_SCHEME = re.compile(
    r"(?:" + _NL + r"[ \t]*){1,65}(?=" + _AUTH_SCHEME_START.pattern + r")"
)


_LINE_LOOKBACK = 4096
_KEY_LINE_PREFIX = re.compile(r"[ \t]*(?:-[ \t]+)*\Z")


def _line_start(text: str, index: int) -> int | None:
    """Offset where the line holding ``index`` starts; None past the look-back window.

    The look-back is a bounded window: a long run of keys on one line (or on LF
    text, where no ``\\r`` exists) costs a window per key, never a scan to offset 0.
    """
    low = max(0, index - _LINE_LOOKBACK)
    brk = max(text.rfind("\n", low, index), text.rfind("\r", low, index))
    if brk >= 0:
        return brk + 1
    return 0 if low == 0 else None


def _line_indent(text: str, index: int) -> int:
    """Width of the leading whitespace of the line holding ``index``.

    A line start beyond the look-back window reads as indent 0. For a key that only
    makes more following lines count as deeper (fail closed); for the line holding
    a value use ``_value_indent``, which reads it as deeper instead.
    """
    start = _line_start(text, index)
    if start is None:
        return 0
    width = 0
    while text[start + width : start + width + 1] in (" ", "\t"):
        width += 1
    return width


def _value_indent(text: str, index: int) -> int:
    """Indent of the line holding a value; past the window it reads as deeper (fail closed)."""
    return (
        _line_indent(text, index)
        if _line_start(text, index) is not None
        else _LINE_LOOKBACK
    )


def _key_indent(text: str, key_start: int) -> int:
    """Column of the key token: the indent a following line must exceed to belong to it.

    ``- token: |`` puts the key at column 2, so ``  user: x`` below it is a sibling.
    A key after anything else on its line (``a=1 token: |``) keeps the line's indent.
    """
    start = _line_start(text, key_start)
    if start is None:
        return 0
    if _KEY_LINE_PREFIX.match(text, start, key_start) is not None:
        return key_start - start
    return _line_indent(text, key_start)


def _continuation_is_deeper(text: str, m: re.Match[str]) -> bool:
    """False when the value sits on a later line that is not indented past the key.

    ``  Authorization:\n  Content-Type: json`` has a sibling key there, not a
    value. A line opening with a scheme word is a value at any indent.
    """
    sep = m.group("sep")
    op = re.search(r"(?:=>|==|:=|->|[=:])", sep)
    after = sep[op.end() :] if op else ""
    if not re.search(r"[\r\n]", after):
        return True
    if _AUTH_SCHEME_START.match(text, m.end()) is not None:
        return True
    return _value_indent(text, m.end()) > _line_indent(text, m.start("name"))


_HEADER_PARAM_COMMA = re.compile(r"[ \t]*,[ \t]*(?=[\r\n])")


def _extend_header_lines(text: str, end: int, key_start: int) -> int:
    """Extend an ``Authorization`` value over its deeper-indented continuation lines.

    A trailing ``,`` that ends the line (a Digest parameter list) is stepped over,
    but only kept in the mask when a deeper line follows it.
    """
    m = _HEADER_PARAM_COMMA.match(text, end)
    after = end if m is None else m.end()
    extended = _extend_over_deeper_lines(text, after, key_start)
    return extended if extended > after else end


def _redact_auth_headers(text: str) -> str:
    out: list[str] = []
    pos = 0
    while True:
        m = _AUTH_HEADER_START.search(text, pos)
        if m is None:
            out.append(text[pos:])
            return "".join(out)
        end = None
        if _continuation_is_deeper(text, m):
            end = _auth_value_end(text, m.end())
            if end is not None:
                end = _extend_opaque_tail(text, m.end(), end)
                end = _extend_header_lines(text, end, m.start("name"))
        out.append(text[pos : m.end()])
        if end is None:
            pos = m.end()
            continue
        out.append(_CREDENTIAL_KEY_REDACTION)
        pos = end


def redact_credential_text(value: str) -> str:
    """Mask credentials in free text; no PII heuristics (email, SSN, card).

    Covers vendor token shapes, URL userinfo, ``Authorization`` headers,
    ``name=value`` / ``name: value`` assignments, CLI ``--password x`` flags and
    secret-named URL query parameters.
    """
    redacted = redact_embedded_credentials(value)
    redacted = _URL_USERINFO_PATTERN.sub(r"\g<scheme>[REDACTED:userinfo]@", redacted)
    redacted = _redact_auth_headers(redacted)
    redacted = _QUERY_PARAM_PATTERN.sub(_redact_query_match, redacted)
    redacted = _BASIC_AUTH_FLAG_PATTERN.sub(_redact_basic_auth_match, redacted)
    redacted = _PAIR_PATTERN.sub(_redact_pair_match, redacted)
    redacted = _redact_cli_text(redacted)
    return _redact_kv_text(redacted)


def _redact_credential_key_value(value: Any) -> Any:
    """Redact a value that sits under a credential-like key name.

    Once a key is credential-like, the ENTIRE subtree beneath it is treated as
    credential material and sensitivity is INHERITED by every descendant
    (M5): every string AND number leaf is masked fully (not value-scanned --
    partial regex masking would leak adjacent unmatched secret material, and a
    ``[REDACTED``-prefixed value must not be trusted as already-safe), while
    booleans and ``None`` pass through unchanged. Containers recurse through
    THIS function (not the value-only scanner) so a secret nested one level
    down -- ``{"api_key": {"value": "sk-..."}}`` -- cannot slip through under
    an innocuous inner key. This function never applies the M5 usage-counter
    exemption: a numeric counter nested inside an already credential-flagged
    subtree (e.g. under ``api_key``) is adversarial-shaped, not legitimate
    telemetry, so it stays masked; the exemption is applied one level up, in
    `redact_sensitive_data`, before a key is ever routed here.

    Note the conservative tradeoff of the shared substring-matching helper:
    values under substring-matching keys such as ``author`` (matches
    ``auth``) or ``tokenizer`` (matches ``token``) are masked too -- a
    safe-side telemetry loss, not a leak.
    """
    if isinstance(value, str):
        return _CREDENTIAL_KEY_REDACTION
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return _CREDENTIAL_KEY_REDACTION
    if isinstance(value, Mapping):
        return {key: _redact_credential_key_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_credential_key_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_credential_key_value(item) for item in value)
    if isinstance(value, set):
        return {_redact_credential_key_value(item) for item in value}
    return redact_sensitive_data(value)


def redact_sensitive_data(value: Any, *, redact_credential_keys: bool = False) -> Any:
    """Return a recursively redacted copy of JSON-like data.

    ``redact_credential_keys`` additionally masks any value whose KEY NAME is
    credential-like (``is_credential_key_name``) -- not just values that match a
    secret VALUE regex. It is OPT-IN and off by default: it hardens egress of
    ARBITRARY user-supplied bags (observability trace ``metadata`` / ``input`` /
    ``output``), where a low-entropy secret can hide under a credential-named key
    and evade the value scan. It is deliberately NOT applied to the typed /
    bounded call sites (auth metadata, trial serialization, config), because the
    substring key match (``auth``, ``token``) would over-redact legitimate
    non-secret fields there -- e.g. ``auth_source``, ``tokenizer`` -- which do
    not carry arbitrary user keys.
    """
    return _redact_sensitive_data(
        value, redact_credential_keys=redact_credential_keys, parent_key=None
    )


def _redact_sensitive_data(
    value: Any, *, redact_credential_keys: bool, parent_key: str | None
) -> Any:
    if isinstance(value, str):
        return redact_sensitive_text(value)

    if isinstance(value, Mapping):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if redact_credential_keys and _is_exempt_numeric_counter(
                item, parent_key=parent_key, key=key_str
            ):
                # M5 exemption: an approved usage-counter/model-parameter
                # numeric leaf is never routed through the credential-subtree
                # collapse below, even though its key name (e.g.
                # "total_tokens") substring-matches the "token" credential
                # root.
                result[key] = _redact_sensitive_data(
                    item,
                    redact_credential_keys=redact_credential_keys,
                    parent_key=key_str,
                )
            elif redact_credential_keys and is_credential_key_name(key_str):
                result[key] = _redact_credential_key_value(item)
            else:
                result[key] = _redact_sensitive_data(
                    item,
                    redact_credential_keys=redact_credential_keys,
                    parent_key=key_str,
                )
        return result

    if isinstance(value, list):
        return [
            _redact_sensitive_data(
                item,
                redact_credential_keys=redact_credential_keys,
                parent_key=parent_key,
            )
            for item in value
        ]

    if isinstance(value, tuple):
        return tuple(
            _redact_sensitive_data(
                item,
                redact_credential_keys=redact_credential_keys,
                parent_key=parent_key,
            )
            for item in value
        )

    if isinstance(value, set):
        return {
            _redact_sensitive_data(
                item,
                redact_credential_keys=redact_credential_keys,
                parent_key=parent_key,
            )
            for item in value
        }

    return value


_RECORD_NAME_FIELDS = frozenset({"name", "key", "header"})
_RECORD_VALUE_FIELD = "value"


def credential_record_value_keys(value: Mapping[Any, Any]) -> frozenset[Any]:
    """Keys of ``value`` holding the secret half of a ``{name, value}`` record.

    ``{"name": "api_key", "value": "..."}`` names the credential in a sibling
    field, so the value's own key (``value``) gives nothing away. The name field
    may be spelled ``name``, ``key`` or ``header`` and the value field ``value``,
    in any letter case. Returns the value-field keys to mask, or an empty set
    when the mapping is not such a record. One definition shared by every
    redactor.
    """
    names = [
        item
        for key, item in value.items()
        if isinstance(key, str)
        and key.lower() in _RECORD_NAME_FIELDS
        and isinstance(item, str)
    ]
    if not any(is_secret_key_name(name) for name in names):
        return frozenset()
    return frozenset(
        key
        for key in value
        if isinstance(key, str) and key.lower() == _RECORD_VALUE_FIELD
    )


def redact_mapping_for_log(value: Any) -> Any:
    """Return a recursively redacted copy of ``value`` safe to write to a log.

    The single primitive behind the INFO/DEBUG trial-config sinks. Any value
    under a credential-like key (:func:`is_secret_key_name`) is masked wholesale
    at any depth, through nested dicts and lists. Other string leaves only have
    credential SHAPES masked (config values such as prompts are not PII-scrubbed
    here). Dataclasses and pydantic-style models are walked field by field and
    exceptions and bytes are scrubbed as text; any other object has its ``repr``
    scrubbed and is replaced by the scrubbed text only when that differs
    (``str`` is never called on it: callers such as the results table count
    those calls). Non-string dict keys are scrubbed the same way. Sets become
    lists and the walk fails closed: any error yields ``LOG_REDACTION_MARKER``
    instead of raising. Count-like keys (``max_tokens``, ``token_count``) are left
    intact. Nesting deeper than ``_LOG_MAX_DEPTH`` is masked, never recursed into.
    """
    try:
        return _redact_for_log(value, set(), 0, _LogWalk())
    except Exception:  # noqa: BLE001 - fail closed: a log line must never raise
        return LOG_REDACTION_MARKER


LOG_REDACTION_MARKER = "***REDACTED***"
# Real configs nest a handful of levels; beyond this the subtree is masked so a
# hostile or accidental 3000-deep structure cannot raise RecursionError.
_LOG_MAX_DEPTH = 100


def _mask_subtree_for_log(value: Any, depth: int, walk: _LogWalk) -> Any:
    """Mask every leaf beneath a credential-like key (bool/None keep shape).

    Mapping keys beneath a credential are scrubbed like any logged key (a vendor
    token shape used as a key is masked; residual: a secret of no recognisable
    shape used as a key under a credential key keeps its key text). Containers are
    walked through ``walk.admit`` like the main walk, so an aliased or cyclic
    subtree spends one shared budget and is then masked whole.
    """
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        if depth > _LOG_MAX_DEPTH or not walk.admit(value):
            return LOG_REDACTION_MARKER
        if isinstance(value, Mapping):
            masked: dict[Any, Any] = {}
            for key, item in value.items():
                safe_key = unique_masked_key(masked, _redact_key_entry(key))
                masked[safe_key] = _mask_subtree_for_log(item, depth + 1, walk)
            return masked
        return [_mask_subtree_for_log(v, depth + 1, walk) for v in value]
    if value is None or isinstance(value, bool):
        return value
    return LOG_REDACTION_MARKER


def _scrub_repr_leaf(value: Any) -> Any:
    """Scrub ``repr(value)``; return the string only when it differs.

    ``str`` is never called (callers such as the results table count those
    calls), and a leaf whose repr holds nothing sensitive keeps its identity.
    """
    text = repr(value)
    scrubbed = redact_credential_text(text)
    return value if scrubbed == text else scrubbed


def _bounded_key_repr() -> reprlib.Repr:
    bounded = reprlib.Repr()
    bounded.maxlevel = 3
    for name in (
        "maxtuple",
        "maxlist",
        "maxset",
        "maxfrozenset",
        "maxdict",
        "maxdeque",
        "maxarray",
    ):
        setattr(bounded, name, 16)
    for name in ("maxstring", "maxlong", "maxother"):
        setattr(bounded, name, 256)
    return bounded


_KEY_REPR = _bounded_key_repr()


def _scrub_key_for_log(key: Any) -> Any:
    """Scrub a mapping key; a key whose ``repr`` cannot be bounded is masked.

    A composite key (aliased tuples) can have a ``repr`` exponentially larger
    than the object, so the text comes from a capped ``reprlib.Repr``. When the
    cap cut anything (``...``) the key can no longer be shown to be free of
    credentials and is replaced by ``LOG_REDACTION_MARKER``: fail closed.
    """
    if isinstance(key, str):
        return redact_embedded_credentials(key)
    if key is None or isinstance(key, (int, float, bool)):
        return key
    text = _KEY_REPR.repr(key)
    if "..." in text:
        return LOG_REDACTION_MARKER
    scrubbed = redact_credential_text(text)
    return key if scrubbed == text else scrubbed


# A composite key is flattened with one shared budget so aliased or deeply
# nested keys cost a bounded amount of work. When the budget, the depth or the
# per-container element cap is hit, the key can no longer be shown to be free of
# credential names, so it is reported under one: the redactor fails closed.
_KEY_NAME_BUDGET = 64
_KEY_NAME_DEPTH = 4
_KEY_ELEMENT_CAP = 16
_UNBOUNDED_KEY_NAME = "secret"


def key_name_candidates(key: Any) -> tuple[str, ...]:
    """Names a (possibly non-string) mapping key can be tested under.

    An ``Enum`` key is known by both its member name and its value, and a
    ``bytes`` key by its decoded text, so ``{Field.PASSWORD: ...}`` and
    ``{b"password": ...}`` are credential-named like their string spellings. A
    ``tuple`` / ``frozenset`` key is tested under every string it holds
    (``('api_key',)``); one too large or too deep to enumerate within the budget
    also carries a credential-like name.
    """
    names: list[str] = []
    budget = _KEY_NAME_BUDGET
    truncated = False
    stack: list[tuple[Any, int]] = [(key, 0)]
    while stack:
        item, depth = stack.pop()
        budget -= 1
        if budget < 0:
            truncated = True
            break
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, (bytes, bytearray)):
            names.append(bytes(item).decode("utf-8", errors="replace"))
        elif isinstance(item, (tuple, frozenset)):
            if depth >= _KEY_NAME_DEPTH:
                truncated = True
                continue
            parts = list(islice(item, _KEY_ELEMENT_CAP + 1))
            if len(parts) > _KEY_ELEMENT_CAP:
                truncated = True
                parts = parts[:_KEY_ELEMENT_CAP]
            stack.extend((part, depth + 1) for part in reversed(parts))
        elif isinstance(item, Enum):
            names.append(item.name)
            raw = item.value
            if isinstance(raw, (bytes, bytearray)):
                names.append(bytes(raw).decode("utf-8", errors="replace"))
            elif isinstance(raw, str):
                names.append(raw)
    if truncated:
        names.append(_UNBOUNDED_KEY_NAME)
    return tuple(names)


def key_hint_for_logging(key: Any) -> str:
    """A single string naming ``key`` for credential tests (see above)."""
    names = key_name_candidates(key)
    return "_".join(names) if names else str(key)


# Containers reached through more than one path (``(t,) * 16`` nested) are
# re-walked once per path, so the work grows exponentially with depth. Every
# re-walk of a container already walked spends its element count from one shared
# budget; once it is spent the aliased subtree is masked (fail closed).
_LOG_REWALK_BUDGET = 10_000


class _LogWalk:
    """State shared by one ``redact_mapping_for_log`` call."""

    __slots__ = ("keepalive", "walked", "budget", "dumps")

    def __init__(self) -> None:
        self.walked: set[int] = set()
        self.keepalive: list[Any] = []  # ids stay unique while the walk runs
        self.budget = _LOG_REWALK_BUDGET
        # ``model_dump()`` result per model: a re-walk reuses the same
        # containers, so the id-based accounting above charges their size.
        self.dumps: dict[int, Any] = {}

    def admit(self, container: Any, cost: int | None = None) -> bool:
        """False when ``container`` is a re-walk the budget can no longer pay for.

        A re-walk costs its element count (``cost`` overrides it for objects
        without a length, such as dataclasses); an empty one is free.
        """
        ident = id(container)
        if ident in self.walked:
            if cost is None:
                try:
                    cost = len(container)
                except TypeError:
                    cost = 1
            if cost > 0:
                self.budget -= cost + 1
            return self.budget >= 0
        self.walked.add(ident)
        self.keepalive.append(container)
        return True


def _hidden_field_value(field: Any, value: Any) -> Any:
    """Value of a dataclass field, or the marker when the field hides its repr."""
    if field.repr is False:
        return LOG_REDACTION_MARKER
    return getattr(value, field.name, None)


def has_class_level_custom_repr(value: Any) -> bool:
    """True for a dataclass declared ``repr=False`` that defines its own ``__repr__``."""
    params = getattr(type(value), "__dataclass_params__", None)
    return (
        params is not None
        and getattr(params, "repr", True) is False
        and type(value).__repr__ is not object.__repr__
    )


def _redact_for_log_leaf(value: Any, seen: set[int], depth: int, walk: _LogWalk) -> Any:
    """Redact a value that is not a str, mapping or sequence."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, type):
        return value
    if is_dataclass(value):
        if id(value) in seen:
            return "<recursion>"
        fields_ = dataclass_fields(value)
        if not walk.admit(value, max(1, len(fields_))):
            return LOG_REDACTION_MARKER
        if has_class_level_custom_repr(value):
            # The class owns its repr (and may hide fields in it): trust that
            # text, scrubbed, rather than walking fields it chose not to show.
            return _scrub_repr_leaf(value)
        return _redact_for_log(
            {f.name: _hidden_field_value(f, value) for f in fields_},
            seen | {id(value)},
            depth,
            walk,
        )
    if isinstance(value, (bytes, bytearray)):
        return redact_credential_text(bytes(value).decode("utf-8", errors="replace"))
    if isinstance(value, BaseException):
        return redact_credential_text(f"{type(value).__name__}: {value}")
    if callable(getattr(type(value), "model_dump", None)):
        # Pydantic-style model: walk the fields so key names are honoured.
        if id(value) in seen:
            return "<recursion>"
        # Admit BEFORE ``model_dump()``: an aliased model whose re-walk the
        # budget can no longer pay for must not be dumped again (a dump copies
        # every field, so dumping first made the budget useless).
        model_fields = getattr(type(value), "model_fields", None)
        field_cost = len(model_fields) if isinstance(model_fields, Mapping) else 1
        if not walk.admit(value, max(1, field_cost)):
            return LOG_REDACTION_MARKER
        dumped = walk.dumps.get(id(value))
        if dumped is None:
            dumped = value.model_dump()
            if isinstance(dumped, dict):
                # A model may hand back its own state; never mask in place.
                dumped = dict(dumped)
                if isinstance(model_fields, Mapping):
                    for name, info in model_fields.items():
                        if getattr(info, "repr", True) is False and name in dumped:
                            dumped[name] = LOG_REDACTION_MARKER
            walk.dumps[id(value)] = dumped
        return _redact_for_log(dumped, seen | {id(value)}, depth, walk)
    return _scrub_repr_leaf(value)


def _rebuild_sequence(value: Any, items: list[Any]) -> Any:
    if isinstance(value, (list, set, frozenset)):
        # Redacted items need not be hashable (dicts), so sets become lists.
        return items
    if hasattr(value, "_make"):
        return type(value)._make(items)
    return tuple(items)


def _redact_entry(value: Any, seen: set[int], depth: int, walk: _LogWalk) -> Any:
    """Redact one entry; an entry that cannot be walked is masked, not raised."""
    try:
        return _redact_for_log(value, seen, depth, walk)
    except Exception:  # noqa: BLE001 - fail closed per entry
        return LOG_REDACTION_MARKER


def _redact_key_entry(key: Any) -> Any:
    try:
        return _scrub_key_for_log(key)
    except Exception:  # noqa: BLE001 - fail closed per entry
        return LOG_REDACTION_MARKER


def _redact_for_log(value: Any, seen: set[int], depth: int, walk: _LogWalk) -> Any:
    if isinstance(value, str):
        return redact_credential_text(value)
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        if depth >= _LOG_MAX_DEPTH:
            return LOG_REDACTION_MARKER
        if id(value) in seen:
            return "<recursion>"
        if not walk.admit(value):
            return LOG_REDACTION_MARKER
        seen = seen | {id(value)}
    if isinstance(value, Mapping):
        out: dict[Any, Any] = {}
        record_value_keys = credential_record_value_keys(value)
        for key, item in value.items():
            try:
                secret_names = [
                    n for n in key_name_candidates(key) if is_secret_key_name(n)
                ]
                if record_value_keys and key in record_value_keys:
                    out[unique_masked_key(out, key)] = _mask_subtree_for_log(
                        item, depth + 1, walk
                    )
                elif secret_names:
                    out[unique_masked_key(out, _redact_key_entry(key))] = (
                        item
                        if is_numeric_token_telemetry(secret_names[0], item)
                        else _mask_subtree_for_log(item, depth + 1, walk)
                    )
                else:
                    safe_key = unique_masked_key(out, _redact_key_entry(key))
                    out[safe_key] = _redact_entry(item, seen, depth + 1, walk)
            except Exception:  # noqa: BLE001 - fail closed per entry
                out[unique_masked_key(out, LOG_REDACTION_MARKER)] = LOG_REDACTION_MARKER
        return out
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        # Namedtuple: walk by field name so a secret-named field is masked.
        walked = _redact_for_log(
            dict(zip(value._fields, value, strict=True)), seen, depth, walk
        )
        if not isinstance(walked, dict):
            return walked
        try:
            namedtuple_type: Any = type(value)
            return namedtuple_type._make(walked.values())
        except Exception:  # noqa: BLE001 - fall back to a plain list
            return list(walked.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_redact_entry(item, seen, depth + 1, walk) for item in value]
        return _rebuild_sequence(value, items)
    return _redact_for_log_leaf(value, seen, depth + 1, walk)
