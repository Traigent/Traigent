"""Revocation and TOTP replay state must only ever forget expired entries."""

from __future__ import annotations

import heapq
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jwt
import pyotp
import pytest

from traigent.security.auth import oidc as oidc_module
from traigent.security.auth.oidc import OIDCAuthProvider
from traigent.security.auth.totp import TOTPAuthProvider
from traigent.utils.exceptions import AuthenticationError


def _token(i: int, exp: float) -> str:
    return jwt.encode({"sub": f"u{i}", "exp": int(exp)}, "k" * 32, algorithm="HS256")


@pytest.fixture
def provider():
    with patch("traigent.security.auth.oidc.PyJWKClient", MagicMock()):
        yield OIDCAuthProvider(
            {
                "client_id": "c",
                "issuer": "https://issuer.example.com",
                "jwks_uri": "https://issuer.example.com/jwks.json",
            }
        )


class TestOIDCRevocationRetention:
    def test_every_live_revocation_survives_past_old_trim_threshold(self, provider):
        exp = time.time() + 3600
        tokens = [_token(i, exp) for i in range(10_001)]
        for t in tokens:
            provider.revoke_token(t)
        assert all(provider._is_revoked(t) for t in tokens)

    def test_only_expired_entries_are_evicted_at_the_live_bound(
        self, provider, monkeypatch
    ):
        monkeypatch.setattr(oidc_module, "_MAX_LIVE_REVOCATIONS", 4, raising=False)
        now = time.time()
        expired = [_token(i, now - 3600) for i in range(2)]
        live = [_token(10 + i, now + 3600) for i in range(2)]
        for t in expired + live:
            provider.revoke_token(t)
        fresh = _token(99, now + 3600)
        provider.revoke_token(fresh)  # at the live bound: expired ones make room
        assert all(provider._is_revoked(t) for t in live + [fresh])
        assert not any(provider._is_revoked(t) for t in expired)

    def test_full_of_live_entries_fails_closed_for_that_token_only(
        self, provider, monkeypatch
    ):
        monkeypatch.setattr(oidc_module, "_MAX_LIVE_REVOCATIONS", 3, raising=False)
        now = time.time()
        live = [_token(i, now + 3600) for i in range(3)]
        for t in live:
            provider.revoke_token(t)
        overflow = _token(50, now + 3600)
        with pytest.raises(AuthenticationError):
            provider.revoke_token(overflow)
        # the overflow-held revocation is still enforced, and so is every older one
        assert provider._is_revoked(overflow)
        assert all(provider._is_revoked(t) for t in live)
        # unrelated tokens are not affected
        assert not provider._is_revoked(_token(77, now + 3600))

    def test_forged_far_future_exp_cannot_lock_out_legit_tokens(
        self, provider, monkeypatch
    ):
        monkeypatch.setattr(oidc_module, "_MAX_LIVE_REVOCATIONS", 50, raising=False)
        monkeypatch.setattr(oidc_module, "_MAX_OVERFLOW_REVOCATIONS", 5, raising=False)
        year_9999 = 253_402_300_000
        for i in range(50):
            provider.revoke_token(_token(i, year_9999))
        for i in range(50, 60):
            with pytest.raises(AuthenticationError):
                provider.revoke_token(_token(i, year_9999))
        legit = _token(999, time.time() + 600)
        # the overflow set absorbed the failures at its own bound, nothing else
        assert len(provider._revocation_overflow) == 5
        assert len(provider._revoked_tokens) == 50
        key = oidc_module._revocation_key(legit)
        assert key not in provider._revoked_tokens
        assert key not in provider._revocation_overflow
        assert not provider._is_revoked(legit)
        # retention is clamped, so forged exp cannot pin memory for years
        wide = time.time() + 48 * 3600 + 60  # 2 * max_token_lifetime + 60 s
        assert max(provider._revoked_tokens.values()) <= wide

    def test_undecodable_token_uses_the_ceiling(self, provider):
        provider.revoke_token("not-a-jwt")
        (until,) = provider._revoked_tokens.values()
        assert until == pytest.approx(time.time() + 24 * 3600 + 120, abs=5)

    def _hs_provider(self, **extra):
        key = "k" * 32
        with patch("traigent.security.auth.oidc.PyJWKClient") as cls:
            cls.return_value.get_signing_key_from_jwt.return_value = MagicMock(key=key)
            prov = OIDCAuthProvider(
                {
                    "client_id": "c",
                    "issuer": "https://issuer.example.com",
                    "jwks_uri": "https://issuer.example.com/jwks.json",
                    "allowed_algorithms": ["HS256"],
                    **extra,
                }
            )
        return prov, key

    def _access(self, key, exp, iat=None, omit_iat=False, sub="u"):
        claims = {
            "sub": sub,
            "aud": "c",
            "iss": "https://issuer.example.com",
            "exp": int(exp),
        }
        if not omit_iat:
            claims["iat"] = int(time.time() - 5 if iat is None else iat)
        return jwt.encode(
            claims,
            key,
            algorithm="HS256",
        )

    def test_access_token_beyond_max_lifetime_is_rejected(self):
        prov, key = self._hs_provider()
        ok = self._access(key, time.time() + 3600)
        assert prov.verify_access_token(ok)["sub"] == "u"
        with pytest.raises(AuthenticationError):
            prov.verify_access_token(self._access(key, time.time() + 48 * 3600))

    def test_max_token_lifetime_is_configurable_and_validated(self):
        prov, key = self._hs_provider(max_token_lifetime=120)
        assert prov.verify_access_token(self._access(key, time.time() + 60))
        with pytest.raises(AuthenticationError):
            prov.verify_access_token(self._access(key, time.time() + 600))
        for bad in (
            0,
            -5,
            "x",
            True,
            float("nan"),
            float("inf"),
            float("-inf"),
            10**400,
        ):
            with pytest.raises(ValueError):
                self._hs_provider(max_token_lifetime=bad)

    def test_retention_ceiling_follows_max_token_lifetime(self):
        prov, key = self._hs_provider(max_token_lifetime=120)
        prov.revoke_token("not-a-jwt")
        (until,) = prov._revoked_tokens.values()
        assert until == pytest.approx(time.time() + 120 + 120, abs=5)  # + 2x skew slack

    def test_lifetime_limit_allows_60s_clock_skew(self):
        prov, key = self._hs_provider()
        iat = int(time.time())
        # the slack is exactly 60 s: +60 is accepted, +61 is not
        assert prov.verify_access_token(self._access(key, iat + 86400 + 60, iat=iat))
        with pytest.raises(AuthenticationError):
            prov.verify_access_token(self._access(key, iat + 86400 + 61, iat=iat))

    def test_id_token_lifetime_limit_is_enforced(self):
        prov, key = self._hs_provider()
        iat = int(time.time())
        too_long = self._access(key, iat + 86400 + 61, iat=iat, sub="user-1")
        assert prov.authenticate_oidc(too_long) is None
        within = self._access(key, iat + 86400 + 59, iat=iat, sub="user-1")
        assert prov.authenticate_oidc(within) is not None

    def test_retention_covers_longest_accepted_token_with_skew(self):
        prov, key = self._hs_provider()
        tok = self._access(key, time.time() + 86400 + 59, iat=time.time())
        assert prov.verify_access_token(tok)
        prov.revoke_token(tok)
        (until,) = prov._revoked_tokens.values()
        assert until >= time.time() + 86400 + 59

    def test_total_lifetime_is_limited_not_just_remaining(self):
        prov, key = self._hs_provider()
        now = time.time()
        # issued 2 days ago with 23 h left: remaining life is under the limit, total
        # (71 h) is not
        with pytest.raises(AuthenticationError):
            prov.verify_access_token(
                self._access(key, now + 23 * 3600, iat=now - 2 * 86400)
            )

    def test_access_token_without_iat_is_rejected(self):
        prov, key = self._hs_provider()
        with pytest.raises(AuthenticationError):
            prov.verify_access_token(
                self._access(key, time.time() + 3600, omit_iat=True)
            )

    def test_revocation_cannot_be_outlived_by_a_long_token(self, monkeypatch):
        """Revoke, let retention lapse and be evicted, then present the token."""
        prov, key = self._hs_provider()
        monkeypatch.setattr(oidc_module, "_MAX_LIVE_REVOCATIONS", 1, raising=False)
        now = time.time()
        long_token = self._access(key, now + 3 * 86400, iat=now - 5)
        prov.revoke_token(long_token)
        real_time = time.time
        monkeypatch.setattr(oidc_module.time, "time", lambda: real_time() + 49 * 3600)
        prov.revoke_token(_token(1, real_time() + 80 * 3600))  # evicts expired
        # eviction really happened: the revocation record is gone
        assert not prov._is_revoked(long_token)
        # remaining life is now under the limit; only the total-life limit stops it
        with pytest.raises(AuthenticationError):
            prov.verify_access_token(long_token)

    def test_repeated_revokes_do_not_grow_the_heap(self, provider, monkeypatch):
        monkeypatch.setattr(oidc_module, "_MAX_LIVE_REVOCATIONS", 50, raising=False)
        far = _token(1, 253_402_300_000)
        for _ in range(1000):
            provider.revoke_token(far)
            provider.revoke_token("not-a-jwt")
        assert len(provider._revoked_tokens) == 2
        assert len(provider._revocation_heap) <= 2 * len(provider._revoked_tokens) + 16
        assert provider._is_revoked(far)

    def test_heap_compaction_drops_stale_items_and_keeps_eviction_correct(
        self, provider
    ):
        now = time.time()
        live = _token(1, now + 3600)
        gone = _token(2, now - 3600)
        provider.revoke_token(live)
        provider.revoke_token(gone)
        # inject stale heap items (as left behind by superseded entries)
        for i in range(100):
            provider._revocation_heap.append((now + 10 + i, f"stale-{i}"))
        provider.revoke_token(_token(3, now + 3600))  # triggers compaction
        assert len(provider._revocation_heap) <= 2 * len(provider._revoked_tokens) + 16
        assert len(provider._revocation_heap) == len(provider._revoked_tokens)
        provider._evict_expired_revocations(now)
        assert provider._is_revoked(live) and not provider._is_revoked(gone)

    def test_revoke_before_issuance_is_rescued_by_re_revoke(self, provider):
        now = time.time()
        iat = now + 300  # token not yet issued when first revoked
        tok = _token(9, iat + 86400)
        provider._revoked_tokens.clear()
        with patch.object(oidc_module.time, "time", return_value=iat - 90000):
            provider.revoke_token(tok)
        first = next(iter(provider._revoked_tokens.values()))
        with patch.object(oidc_module.time, "time", return_value=iat + 30):
            for _ in range(1000):
                provider.revoke_token(tok)
        (until,) = provider._revoked_tokens.values()
        assert until > first
        assert until >= iat + 86400  # survives through the token's exp
        assert len(provider._revocation_heap) <= 2 * len(provider._revoked_tokens) + 16

    def test_eviction_drops_expired_and_keeps_live(self, provider, monkeypatch):
        monkeypatch.setattr(oidc_module, "_MAX_LIVE_REVOCATIONS", 3, raising=False)
        now = time.time()
        old = _token(0, now - 3600)
        provider.revoke_token(old)
        provider.revoke_token(_token(1, now + 3600))
        provider.revoke_token(_token(2, now + 3600))
        provider.revoke_token(_token(3, now + 3600))
        assert not provider._is_revoked(old)
        assert len(provider._revoked_tokens) == 3
        assert len(provider._revocation_heap) >= 3

    @pytest.mark.parametrize("bad", [float("inf"), float("nan"), 1e400, 10**400])
    def test_non_finite_exp_falls_back_to_ceiling(self, provider, bad):
        import base64
        import json

        def b64(d):
            return (
                base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
            )

        tok = b64({"alg": "none"}) + "." + b64({"sub": "u", "exp": bad}) + ".sig"
        provider.revoke_token(tok)  # must not raise OverflowError/ValueError
        assert provider._is_revoked(tok)
        (until,) = provider._revoked_tokens.values()
        assert until == pytest.approx(time.time() + 24 * 3600 + 120, abs=5)

    def test_revoke_before_valid_with_ahead_idp_clock_covered_first_time(
        self, provider
    ):
        now = 1_800_000_000.0
        iat = now + 200  # IdP clock 200 s ahead of ours
        tok = _token(8, iat + 86400)
        with patch.object(oidc_module.time, "time", return_value=now):
            provider.revoke_token(tok)
        (until,) = provider._revoked_tokens.values()
        assert until >= iat + 86400 + 59  # 1 s margin under exp + 60 s slack

    def test_claim_fingerprint_is_keyed(self):
        import hashlib

        fp = OIDCAuthProvider._claim_fingerprint("alice@example.com")
        plain = hashlib.sha256(b"alice@example.com").hexdigest()[:16]
        assert fp.startswith("sha256:")
        assert fp != "sha256:" + plain
        assert fp == OIDCAuthProvider._claim_fingerprint("alice@example.com")

    def test_concurrent_revocations_all_recorded(self, provider):
        # Force the check-then-insert interleaving: the first two callers of
        # ``get`` rendezvous at a barrier, so without the revocation lock both
        # see "absent" and both push a heap entry.  With the lock the second
        # caller is blocked, the barrier times out for the first, and the
        # state stays consistent.
        class RendezvousDict(dict):
            def __init__(self):
                super().__init__()
                self.barrier = threading.Barrier(2, timeout=0.5)
                self.arrivals = 0
                self.guard = threading.Lock()

            def get(self, key, default=None):
                value = super().get(key, default)
                with self.guard:
                    self.arrivals += 1
                    first_two = self.arrivals <= 2
                if first_two:
                    try:
                        self.barrier.wait()
                    except threading.BrokenBarrierError:
                        pass
                return value

        provider._revoked_tokens = RendezvousDict()
        tok = _token(1, time.time() + 3600)
        threads = [
            threading.Thread(target=provider.revoke_token, args=(tok,))
            for _ in range(2)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert provider._is_revoked(tok)
        assert len(provider._revoked_tokens) == 1
        assert len(provider._revocation_heap) == 1  # no duplicate heap item


@pytest.fixture
def totp():
    return TOTPAuthProvider()


class TestTOTPReplayRetention:
    def test_no_used_code_is_forgotten_inside_window(self, totp):
        secret = totp.generate_totp_secret()
        codes = [f"{100000 + i}" for i in range(12)]
        with patch("pyotp.TOTP") as cls:
            cls.return_value.verify.return_value = True
            accepted = [c for c in codes if totp.verify_totp_code(c, secret, "u")]
            assert len(accepted) == 12
            assert not any(totp.verify_totp_code(c, secret, "u") for c in codes)

    def test_full_live_history_fails_closed(self, totp):
        secret = totp.generate_totp_secret()
        with patch("pyotp.TOTP") as cls:
            cls.return_value.verify.return_value = True
            results = [
                totp.verify_totp_code(f"{100000 + i}", secret, "u") for i in range(20)
            ]
        assert results == [True] * 16 + [False] * 4
        assert len(totp._used_codes["u"]) == 16

    def test_window_two_code_not_replayable_at_plus_100s(self, totp, monkeypatch):
        from datetime import UTC, datetime, timedelta

        from traigent.security.auth import totp as totp_module

        clock = {"now": datetime(2030, 1, 1, tzinfo=UTC)}

        class FakeDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock["now"]

        monkeypatch.setattr(totp_module, "datetime", FakeDatetime)
        secret = totp.generate_totp_secret()
        with patch("pyotp.TOTP") as cls:
            cls.return_value.verify.return_value = True
            assert totp.verify_totp_code("123456", secret, "u", window=2) is True
            clock["now"] += timedelta(seconds=100)  # still inside a 150 s window
            assert totp.verify_totp_code("123456", secret, "u", window=2) is False
            clock["now"] += timedelta(seconds=51)
            assert totp.verify_totp_code("123456", secret, "u", window=2) is True

    def test_mixed_windows_cannot_replay_a_narrow_window_code(self, totp, monkeypatch):
        from datetime import UTC, datetime, timedelta

        from traigent.security.auth import totp as totp_module

        clock = {"now": datetime(2030, 1, 1, tzinfo=UTC)}

        class FakeDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock["now"]

        monkeypatch.setattr(totp_module, "datetime", FakeDatetime)
        secret = totp.generate_totp_secret()
        with patch("pyotp.TOTP") as cls:
            cls.return_value.verify.return_value = True
            assert totp.verify_totp_code("123456", secret, "u", window=0) is True
            clock["now"] += timedelta(seconds=40)
            assert totp.verify_totp_code("123456", secret, "u", window=2) is False

    def test_user_pruning_does_not_scan_all_users(self, totp):
        from datetime import UTC, datetime, timedelta

        def _no_scan(self, *a, **k):
            raise AssertionError("scanned all users")

        class NoScan(dict):
            # the usual ways to walk all entries; point lookups stay allowed
            __iter__ = keys = values = items = copy = _no_scan

        secret = totp.generate_totp_secret()
        totp._code_expiry = NoScan()
        totp._used_codes = NoScan()
        with patch("pyotp.TOTP") as cls:
            cls.return_value.verify.return_value = True
            for i in range(200):
                assert totp.verify_totp_code("123456", secret, f"user{i}") is True
        # expired users are still dropped correctly
        past = datetime.now(UTC) - timedelta(seconds=1)
        totp._code_expiry["user0"] = past
        totp._expiry_heap.append((past, "user0"))
        heapq.heapify(totp._expiry_heap)
        totp._drop_expired_users()
        assert "user0" not in totp._code_expiry and "user0" not in totp._used_codes
        assert "user1" in totp._code_expiry

    def test_frequent_logins_never_lock_the_user_out(self, totp, monkeypatch):
        from datetime import UTC, datetime, timedelta

        from traigent.security.auth import totp as totp_module

        clock = {"now": datetime(2030, 1, 1, tzinfo=UTC)}

        class FakeDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock["now"]

        monkeypatch.setattr(totp_module, "datetime", FakeDatetime)
        secret = totp.generate_totp_secret()
        with patch("pyotp.TOTP") as cls:
            cls.return_value.verify.return_value = True
            for i in range(20):  # 10 minutes at a 30 s cadence
                assert totp.verify_totp_code(f"{100000 + i}", secret, "u") is True
                clock["now"] += timedelta(seconds=30)
        assert len(totp._used_codes["u"]) <= 6

    def test_concurrent_same_code_accepted_once(self, totp, monkeypatch):
        real_verify = pyotp.TOTP.verify

        def slow_verify(self, *a, **k):
            time.sleep(0.05)  # widen the check-then-record race window
            return real_verify(self, *a, **k)

        monkeypatch.setattr(pyotp.TOTP, "verify", slow_verify)
        secret = totp.generate_totp_secret()
        code = pyotp.TOTP(secret).now()
        barrier = threading.Barrier(16)
        results: list[bool] = []

        def go() -> None:
            barrier.wait()
            results.append(totp.verify_totp_code(code, secret, "u"))

        threads = [threading.Thread(target=go) for _ in range(16)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert results.count(True) == 1


class _FakeClock:
    """Epoch-seconds clock shared by the modules under test."""

    def __init__(self, now: float) -> None:
        self.now = now

    def time(self) -> float:
        return self.now


class TestRetentionBoundaries:
    def test_revoked_token_from_ahead_idp_stays_revoked_until_exp(self, monkeypatch):
        """IdP clock ahead by max_token_lifetime, largest accepted total life."""
        import datetime as dt

        import jwt.api_jwt as api_jwt

        lifetime = 3600
        clock = _FakeClock(1_900_000_000.0)

        class FakeDatetime(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls.fromtimestamp(clock.now, tz=tz)

        monkeypatch.setattr(api_jwt, "datetime", FakeDatetime)
        monkeypatch.setattr(oidc_module, "time", clock)
        key = "k" * 32
        with patch("traigent.security.auth.oidc.PyJWKClient") as cls:
            cls.return_value.get_signing_key_from_jwt.return_value = MagicMock(key=key)
            prov = OIDCAuthProvider(
                {
                    "client_id": "c",
                    "issuer": "https://issuer.example.com",
                    "jwks_uri": "https://issuer.example.com/jwks.json",
                    "allowed_algorithms": ["HS256"],
                    "max_token_lifetime": lifetime,
                }
            )
        start = clock.now
        iat = start + lifetime  # IdP clock ahead by exactly max_token_lifetime
        exp = iat + lifetime + 60  # largest total lifetime the limit allows
        token = jwt.encode(
            {
                "sub": "u",
                "aud": "c",
                "iss": "https://issuer.example.com",
                "iat": int(iat),
                "exp": int(exp),
            },
            key,
            algorithm="HS256",
        )
        prov.revoke_token(token)

        clock.now = exp - 1  # the token is still unexpired here
        with prov._revocation_lock:
            prov._evict_expired_revocations(clock.now)
        assert prov._is_revoked(token)
        with pytest.raises(AuthenticationError, match="has been revoked"):
            prov.verify_access_token(token)

    def test_re_revoking_a_live_token_at_the_live_bound_does_not_raise(
        self, provider, monkeypatch
    ):
        monkeypatch.setattr(oidc_module, "_MAX_LIVE_REVOCATIONS", 2, raising=False)
        now = time.time()
        a, b = _token(1, now + 3600), _token(2, now + 3600)
        provider.revoke_token(a)
        provider.revoke_token(b)
        provider.revoke_token(a)  # already live: nothing new to make room for
        assert a not in provider._revocation_overflow
        assert provider._is_revoked(a) and provider._is_revoked(b)

    def test_re_revoking_an_overflow_token_when_both_bounds_are_full(
        self, provider, monkeypatch
    ):
        monkeypatch.setattr(oidc_module, "_MAX_LIVE_REVOCATIONS", 1, raising=False)
        monkeypatch.setattr(oidc_module, "_MAX_OVERFLOW_REVOCATIONS", 1, raising=False)
        now = time.time()
        provider.revoke_token(_token(1, now + 3600))  # fills the live set
        spill = _token(2, now + 3600)
        with pytest.raises(AuthenticationError):
            provider.revoke_token(spill)  # fills the overflow set
        with pytest.raises(AuthenticationError) as excinfo:
            provider.revoke_token(spill)  # already held: not "not recorded"
        assert str(excinfo.value) == "Revocation list full"
        assert provider._is_revoked(spill)

    def test_expired_overflow_entries_are_pruned(self, provider, monkeypatch):
        monkeypatch.setattr(oidc_module, "_MAX_LIVE_REVOCATIONS", 1, raising=False)
        monkeypatch.setattr(oidc_module, "_MAX_OVERFLOW_REVOCATIONS", 1, raising=False)
        clock = _FakeClock(1_900_000_000.0)
        monkeypatch.setattr(oidc_module, "time", clock)
        provider.revoke_token(_token(1, clock.now + 20000))  # outlives the spill
        spill = _token(2, clock.now + 600)
        with pytest.raises(AuthenticationError):
            provider.revoke_token(spill)  # lands in the overflow set
        assert provider._is_revoked(spill)
        clock.now += 3600  # the spill expired, the live entry has not
        fresh = _token(3, clock.now + 600)
        with pytest.raises(AuthenticationError):
            provider.revoke_token(fresh)  # the stale spill makes room for it
        assert len(provider._revocation_overflow) == 1
        assert not provider._is_revoked(spill)
        assert provider._is_revoked(fresh)

    def test_totp_code_accepted_at_window_start_is_refused_until_it_expires(
        self, totp, monkeypatch
    ):
        import datetime as dt

        import pyotp.totp as pyotp_totp

        from traigent.security.auth import totp as totp_module

        clock = _FakeClock(1_900_000_020.0)
        assert clock.now % 30 == 0

        class FakeDatetime(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls.fromtimestamp(clock.now, tz=tz)

        class FakeDatetimeModule:
            datetime = FakeDatetime
            timedelta = dt.timedelta
            timezone = dt.timezone

        fake_time = SimpleNamespace(**{**vars(time), "time": lambda: clock.now})

        # Older pyotp reads the clock through datetime, newer pyotp through time.
        monkeypatch.setattr(pyotp_totp, "datetime", FakeDatetimeModule())
        monkeypatch.setattr(pyotp_totp, "time", fake_time, raising=False)
        monkeypatch.setattr(totp_module, "datetime", FakeDatetime)
        secret = pyotp.random_base32()
        base = clock.now
        code = pyotp.TOTP(secret).at(base + 60)  # first acceptable at ``base``
        assert totp.verify_totp_code(code, secret, "u", window=2) is True
        clock.now = base + 149.5  # pyotp still accepts it this far in
        assert pyotp.TOTP(secret).verify(code, valid_window=2)
        assert totp.verify_totp_code(code, secret, "u", window=2) is False
