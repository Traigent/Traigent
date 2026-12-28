"""Production JWT validation must enforce the claims it declares as required.

PyJWT 2.x only honours ``options["require"]``; ``require_*`` keys are ignored.
These tests use real signed tokens (only the JWKS network fetch is stubbed).
"""

from __future__ import annotations

import time
from datetime import datetime
from types import SimpleNamespace

import pytest

jwt = pytest.importorskip("jwt")
rsa = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.rsa")

from traigent.security.jwt_validator import (  # noqa: E402
    JWTInvalidError,
    SecureJWTValidator,
    ValidationMode,
)

ISSUER = "https://issuer.example.com"
AUDIENCE = "traigent"


@pytest.fixture(scope="module")
def key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _validator(key, **kwargs) -> SecureJWTValidator:
    validator = SecureJWTValidator(
        jwks_url="https://issuer.example.com/jwks.json",
        issuer=ISSUER,
        audience=AUDIENCE,
        validation_mode=ValidationMode.PRODUCTION,
        **kwargs,
    )
    signing_key = SimpleNamespace(
        key=key.public_key(), algorithm_name="RS256", key_id="k1"
    )
    validator._jwks_client = SimpleNamespace(
        get_signing_key_from_jwt=lambda _token: signing_key
    )
    return validator


def _token(key, **drop) -> str:
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "u",
        "iat": now - 5,
        "nbf": now - 5,
        "exp": now + 600,
        "jti": f"jti-{time.time_ns()}",
    }
    for name in drop.get("without", ()):
        claims.pop(name)
    claims.update(drop.get("extra", {}))
    return jwt.encode(claims, key, algorithm="RS256")


def test_complete_token_is_accepted(key):
    assert _validator(key).validate_token(_token(key)).valid is True


@pytest.mark.parametrize("missing", ["exp", "iat", "nbf", "jti"])
def test_missing_required_claim_is_rejected(key, missing):
    result = _validator(key).validate_token(_token(key, without=[missing]))
    assert result.valid is False
    assert missing in (result.error or "")


def test_optional_claims_may_be_omitted_when_not_required(key):
    validator = _validator(key, require_nbf=False, require_jti=False)
    token = _token(key, without=["nbf", "jti"])
    assert validator.validate_token(token).valid is True


def test_future_nbf_is_rejected_even_when_not_required(key):
    validator = _validator(key, require_nbf=False)
    token = _token(key, extra={"nbf": int(time.time()) + 3600})
    assert validator.validate_token(token).valid is False


def test_jti_replay_detected_and_missing_jti_does_not_poison(key):
    validator = _validator(key)
    token = _token(key)
    assert validator.validate_token(token).valid is True
    replay = validator.validate_token(token)
    assert replay.valid is False and "replay" in (replay.error or "").lower()
    # A rejected jti-less token must not be recorded as a None "seen" id.
    assert validator.validate_token(_token(key, without=["jti"])).valid is False
    assert None not in validator._seen_jti


@pytest.mark.parametrize("bad_jti", ["", 123, ["a"]])
def test_non_string_or_empty_jti_is_rejected(key, bad_jti):
    token = _token(key, extra={"jti": bad_jti})
    assert _validator(key).validate_token(token).valid is False


def test_seen_jti_is_pruned_after_token_expiry(key, monkeypatch):

    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)

    def sign(at: int, jti: str) -> str:
        claims = {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "sub": "u",
            "iat": at - 5,
            "nbf": at - 5,
            "exp": at + 600,
            "jti": jti,
        }
        return jwt.encode(claims, key, algorithm="RS256")

    validator = _validator(key)
    assert validator.validate_token(sign(base, "first")).valid is True
    assert validator._seen_jti == {"first"}

    later = base + 7200
    clock.set(later)
    assert validator.validate_token(sign(later, "other")).valid is True
    assert validator._seen_jti == {"other"}
    assert [j for _, j in validator._jti_heap] == ["other"]


def test_jti_eviction_only_touches_due_entries(key, monkeypatch):
    import traigent.security.jwt_validator as jv

    validator = _validator(key)
    now = 1_800_000_000.0
    clock = _Clock(monkeypatch, now)
    for i in range(1000):
        validator._register_jti({"jti": f"j{i}", "exp": now + 100 + i}, now - 5)
    pops = []
    real_pop = jv.heapq.heappop
    monkeypatch.setattr(jv.heapq, "heappop", lambda h: pops.append(1) or real_pop(h))

    class _NoScan(set):
        def __iter__(self):  # a full scan would call this
            raise AssertionError("eviction must not scan every live jti")

    validator._seen_jti = _NoScan(validator._seen_jti)

    # Nothing is due: registering one more token pops nothing.
    validator._register_jti({"jti": "new", "exp": now + 100}, now - 5)
    assert pops == []
    assert len(validator._seen_jti) == 1001

    # Exactly the entries whose retention ended are evicted, and replay of
    # a live one is still caught.
    later = now + 100 + 30 + 2  # j0..j2 (retained to +130..+132) and "new"
    clock.set(later)
    validator._register_jti({"jti": "after", "exp": later + 600}, later - 5)
    assert len(pops) == 4
    assert "j0" not in validator._seen_jti and "new" not in validator._seen_jti
    assert "j3" in validator._seen_jti
    with pytest.raises(jv.JWTSecurityError):
        validator._register_jti({"jti": "j500", "exp": now + 600}, now - 5)


def test_replay_at_retention_edge_survives_concurrent_eviction(key, monkeypatch):
    """A concurrent validation evicting X between A's decode and registration
    must not let A accept the replay of X as new."""

    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)

    def sign(iat: int, exp: int, jti: str) -> str:
        claims = {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "sub": "u",
            "iat": iat,
            "nbf": base,
            "exp": exp,
            "jti": jti,
        }
        return jwt.encode(claims, key, algorithm="RS256")

    validator = _validator(key)
    x = sign(base, base + 10, "X")
    other = sign(base + 30, base + 900, "Y")
    assert validator.validate_token(x).valid is True

    original = validator._perform_security_checks

    def stalled(payload):
        # Thread A is between decode and registration; thread C validates
        # another token after X's retention ended and evicts X.
        if payload.get("jti") == "X":
            clock.set(base + 10 + 30.1)
            assert validator.validate_token(other).valid is True
            assert "X" not in validator._seen_jti
        return original(payload)

    monkeypatch.setattr(validator, "_perform_security_checks", stalled)
    clock.set(base + 10 + 29.9)
    assert validator.validate_token(x).valid is False
    assert "X" not in validator._seen_jti


def test_replay_after_evicted_stays_rejected_across_backward_clock_step(
    key, monkeypatch
):
    """An NTP step back after X was evicted must not let X be replayed."""

    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)

    def sign(iat: int, exp: int, jti: str) -> str:
        claims = {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "sub": "u",
            "iat": iat,
            "nbf": base,
            "exp": exp,
            "jti": jti,
        }
        return jwt.encode(claims, key, algorithm="RS256")

    validator = _validator(key)
    x = sign(base, base + 10, "X")
    other = sign(base + 30, base + 900, "Y")
    assert validator.validate_token(x).valid is True

    # Another request after X's retention (exp + skew = base + 40) evicts X.
    clock.set(base + 10 + 30.5)
    assert validator.validate_token(other).valid is True
    assert "X" not in validator._seen_jti

    # Wall clock steps back 1.5 s, inside X's retention: replay still refused.
    clock.step_wall(base + 10 + 29.0)
    replay = validator.validate_token(x)
    assert replay.valid is False
    assert "X" not in validator._seen_jti


def test_clear_jti_cache_keeps_eviction_watermark(key, monkeypatch):
    validator = _validator(key)
    now = 1_800_000_000.0
    clock = _Clock(monkeypatch, now)
    validator._register_jti({"jti": "a", "exp": now + 10}, now - 5)
    clock.set(now + 41)
    validator._register_jti({"jti": "b", "exp": now + 900}, now + 25)
    assert validator._jti_evicted_through == now + 10 + validator.max_clock_skew
    validator.clear_jti_cache()
    assert validator._jti_evicted_through == now + 10 + validator.max_clock_skew


def test_numeric_string_iat_is_a_warning_not_an_unexpected_error(key, caplog):
    import logging

    token = _token(key, extra={"iat": str(int(time.time()) - 5)})
    with caplog.at_level(logging.WARNING):
        result = _validator(key).validate_token(token)
    assert result.valid is False
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_far_future_exp_cannot_pin_jti_beyond_max_token_age(key, monkeypatch):
    validator = _validator(key)
    now = int(time.time())
    token = _token(
        key, extra={"iat": now - 5, "nbf": now - 5, "exp": now + 10 * 365 * 86400}
    )
    assert validator.validate_token(token).valid is True
    assert len(validator._seen_jti) == 1

    boundary = now - 5 + validator.MAX_TOKEN_AGE_SECONDS + validator.max_clock_skew + 1
    clock = _Clock(monkeypatch, now)
    clock.set(boundary)
    # A later registration prunes the entry (PyJWT reads the real clock, so
    # drive the registration directly); the old token is then rejected by the
    # age check alone, so eviction cannot enable a replay.
    validator._register_jti({"jti": "fresh", "exp": boundary + 600}, boundary - 5)
    assert validator._seen_jti == {"fresh"}
    replay = validator.validate_token(token)
    assert replay.valid is False
    assert "age" in (replay.error or "").lower()


def test_replay_inside_retention_window_is_rejected(key, monkeypatch):
    validator = _validator(key)
    now = int(time.time())
    token = _token(
        key, extra={"iat": now - 5, "nbf": now - 5, "exp": now + 10 * 365 * 86400}
    )
    assert validator.validate_token(token).valid is True
    clock = _Clock(monkeypatch, now)
    clock.set(now - 5 + validator.MAX_TOKEN_AGE_SECONDS)
    assert validator.validate_token(token).valid is False
    assert len(validator._seen_jti) == 1


def test_rejected_token_does_not_record_its_jti(key):
    validator = _validator(key)
    now = int(time.time())
    too_old = _token(key, extra={"iat": now - 7200, "nbf": now - 7200})
    result = validator.validate_token(too_old)
    assert result.valid is False
    assert len(validator._seen_jti) == 0
    assert validator._jti_heap == []


class _FrozenDatetime(datetime):
    """``datetime`` whose ``now`` follows the test clock (PyJWT's clock)."""

    clock = 0.0

    @classmethod
    def now(cls, tz=None):
        return datetime.fromtimestamp(cls.clock, tz)


@pytest.mark.parametrize(
    ("iat_offset", "exp_offset"),
    [
        (0, 10),  # short exp: retention bounded by exp, PyJWT leeway still accepts
        (0, 3630),  # exp just beyond max age
        (0, 10 * 365 * 86400),  # far-future exp
        (20, 900),  # iat in the future, within clock skew
        (0.5, 900),  # fractional iat
    ],
)
def test_replay_never_accepted_across_eviction_boundary(
    key, monkeypatch, iat_offset, exp_offset
):
    """Drive BOTH clocks (jti retention and PyJWT) across the eviction edge.

    Registers a token at its first accepted instant, then replays it at every
    later instant; no replay may ever be accepted.  Dropping the clock-skew
    term from the retention expiry makes this fail for the short-exp case.
    """

    base = 1_800_000_000
    validator = _validator(key)
    token = jwt.encode(
        {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "sub": "u",
            "iat": base + iat_offset,
            "nbf": base,
            "exp": base + exp_offset,
            "jti": "j1",
        },
        key,
        algorithm="RS256",
    )
    clock = _Clock(monkeypatch, base)

    def at(instant: float):
        clock.set(instant)
        return validator.validate_token(token)

    assert at(base).valid is True
    horizon = base + min(exp_offset, 3600) + 120
    accepted = [t for t in range(base + 5, horizon, 5) if at(float(t)).valid]
    assert accepted == []


class _Clock:
    """Test clock: wall time (also PyJWT's), a suspend-blind monotonic clock
    and a suspend-aware boot clock (CLOCK_BOOTTIME).

    ``set`` moves real time (wall, monotonic and boot advance together when
    moving forward); ``step_wall`` moves only the wall clock, like an NTP
    step; ``suspend`` advances wall and boot but not monotonic.
    """

    def __init__(self, monkeypatch, start: float, *, boottime: bool = True) -> None:
        import traigent.security.jwt_validator as jv

        self.wall = float(start)
        self.mono = float(start)
        self.boot = float(start)
        _FrozenDatetime.clock = self.wall
        ns = SimpleNamespace(time=lambda: self.wall, monotonic=lambda: self.mono)
        if boottime:
            ns.CLOCK_BOOTTIME = 7
            ns.clock_gettime = lambda clk: self.boot if clk == 7 else self.mono
        monkeypatch.setattr(jv, "time", ns)
        monkeypatch.setattr("jwt.api_jwt.datetime", _FrozenDatetime)

    def set(self, instant: float) -> None:
        delta = max(instant - self.wall, 0.0)
        self.mono += delta
        self.boot += delta
        self.step_wall(instant)

    def suspend(self, seconds: float) -> None:
        self.boot += seconds
        self.step_wall(self.wall + seconds)

    def step_wall(self, instant: float) -> None:
        self.wall = _FrozenDatetime.clock = float(instant)

    @property
    def now(self) -> float:
        return self.wall


def _sign(key, jti: str, iat: float, exp: float) -> str:
    return jwt.encode(
        {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "sub": "u",
            "iat": iat,
            "nbf": iat,
            "exp": exp,
            "jti": jti,
        },
        key,
        algorithm="RS256",
    )


def test_forward_wall_step_then_correction_does_not_refuse_fresh_tokens(
    key, monkeypatch
):
    """A forward wall-clock excursion (later corrected) must not inflate the
    eviction watermark and refuse never-seen, fresh short-lived tokens."""
    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)
    validator = _validator(key)
    assert validator.validate_token(_sign(key, "A", base, base + 600)).valid is True

    clock.step_wall(base + 1800)  # bad NTP step / VM resume: wall jumps ahead
    stepped = validator.validate_token(_sign(key, "Z", base + 1800, base + 1800 + 60))
    assert stepped.valid is True
    clock.set(base + 20)  # still no real time passed beyond 20 s
    clock.step_wall(base + 20)  # correction back
    for i in range(10):
        clock.set(base + 20 + i)
        fresh = _sign(key, f"F{i}", base + 20 + i, base + 20 + i + 300)
        assert validator.validate_token(fresh).valid is True, i
    assert validator._jti_evicted_through < base + 20


def test_forward_wall_step_does_not_evict_early(key, monkeypatch):
    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)
    validator = _validator(key)
    token = _sign(key, "A", base, base + 600)
    assert validator.validate_token(token).valid is True
    clock.step_wall(base + 700)  # past exp+skew on the wall clock only
    validator.validate_token(_sign(key, "B", base + 700, base + 900))
    assert "A" in validator._seen_jti  # elapsed time is ~0, record kept


def test_forward_clock_step_logs_warning(key, monkeypatch, caplog):
    import logging

    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)
    validator = _validator(key)
    assert validator.validate_token(_sign(key, "A", base, base + 600)).valid is True
    clock.step_wall(base + 1800)
    with caplog.at_level(logging.WARNING, logger="traigent.security.jwt_validator"):
        for name in ("B", "C", "D"):
            token = _sign(key, name, base + 1800, base + 1900)
            assert validator.validate_token(token).valid is True
    warnings = [r for r in caplog.records if "ahead of elapsed time" in r.getMessage()]
    assert len(warnings) == 1  # logged once per excursion, not per token


def test_forward_clock_step_warning_rearms_after_recovery(key, monkeypatch, caplog):
    import logging

    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)
    validator = _validator(key)
    assert validator.validate_token(_sign(key, "A", base, base + 600)).valid is True

    def warnings():
        return [r for r in caplog.records if "ahead of elapsed time" in r.getMessage()]

    with caplog.at_level(logging.WARNING, logger="traigent.security.jwt_validator"):
        clock.step_wall(base + 1800)  # first excursion
        assert (
            validator.validate_token(_sign(key, "B", base + 1800, base + 1900)).valid
            is True
        )
        assert len(warnings()) == 1
        clock.step_wall(base)  # recovery: wall no longer ahead
        assert validator.validate_token(_sign(key, "C", base, base + 100)).valid is True
        assert len(warnings()) == 1
        clock.step_wall(base + 3600)  # a NEW forward step
        assert (
            validator.validate_token(_sign(key, "D", base + 3600, base + 3700)).valid
            is True
        )
    assert len(warnings()) == 2  # re-armed


@pytest.mark.parametrize("jti", [123, 1.5, b"x", ["a"], "", None])
def test_register_jti_rejects_non_string_jti(key, jti):
    validator = _validator(key)
    with pytest.raises(JWTInvalidError):
        validator._register_jti({"jti": jti, "exp": 2_000_000_000}, 1_800_000_000)
    assert not validator._seen_jti


def test_eviction_still_happens_when_both_clocks_advance(key, monkeypatch):
    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)
    validator = _validator(key)
    for i in range(50):
        clock.set(base + i * 100)
        t = _sign(key, f"j{i}", base + i * 100, base + i * 100 + 60)
        assert validator.validate_token(t).valid is True
    # Each token is retained ~60 s + skew; only the latest few can be live.
    assert len(validator._seen_jti) <= 2
    assert len(validator._jti_heap) == len(validator._seen_jti)


def test_forward_step_before_first_registration_then_correction(key, monkeypatch):
    """The anchor is taken at construction, not at first registration: a wall
    step that lands before the first token must not inflate the watermark."""
    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)
    validator = _validator(key)  # anchored at base
    clock.step_wall(base + 1800)  # step after start, before any registration
    assert validator.validate_token(_sign(key, "A", base + 1800, base + 1860)).valid
    clock.set(base + 1800 + 200)  # 200 s of real time pass while stepped
    assert validator.validate_token(_sign(key, "B", base + 2000, base + 2300)).valid
    clock.step_wall(base + 200)  # correction back to true time
    for i in range(10):
        clock.set(base + 200 + i)
        fresh = _sign(key, f"F{i}", base + 200 + i, base + 200 + i + 300)
        assert validator.validate_token(fresh).valid is True, i
    assert validator._jti_evicted_through < base + 200


def test_suspend_keeps_retention_bounded_with_boottime_clock(key, monkeypatch):
    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)
    validator = _validator(key)
    for _ in range(10):
        for _ in range(60):  # 1 h active at 60 s cadence
            clock.set(clock.wall + 60)
            t = _sign(key, f"j{clock.wall}", clock.wall, clock.wall + 300)
            assert validator.validate_token(t).valid is True
        clock.suspend(8 * 3600)
    # Normal retention is (300 + skew) / 60 s ~ 6 entries; suspend-blind
    # eviction would retain thousands.
    assert len(validator._seen_jti) <= 10


def test_without_boottime_clock_suspend_only_extends_retention(key, monkeypatch):
    base = 1_800_000_000
    clock = _Clock(monkeypatch, base, boottime=False)
    validator = _validator(key)
    token = _sign(key, "A", base, base + 600)
    assert validator.validate_token(token).valid is True
    clock.suspend(3600)  # monotonic frozen: record is kept, never dropped early
    validator.validate_token(_sign(key, "B", clock.wall, clock.wall + 60))
    assert "A" in validator._seen_jti


def test_no_stepped_warning_for_normal_operation(key, monkeypatch, caplog):
    import logging

    base = 1_800_000_000
    clock = _Clock(monkeypatch, base)
    validator = _validator(key)
    with caplog.at_level(logging.WARNING, logger="traigent.security.jwt_validator"):
        for i in range(5):
            clock.set(base + i * 10)
            validator.validate_token(_sign(key, f"n{i}", base + i * 10, base + 900))
    assert not caplog.records
