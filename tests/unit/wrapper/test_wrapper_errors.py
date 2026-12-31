"""Tests for traigent.wrapper.errors module."""

from traigent.wrapper.errors import (
    BadRequestError,
    HybridAPIError,
    RateLimitError,
    RequestTimeoutError,
    ServiceUnavailableError,
    UnauthorizedError,
)


class TestHybridAPIError:
    def test_base_error_attributes(self) -> None:
        err = HybridAPIError(
            "test error",
            status_code=418,
            error_code="TEAPOT",
            details={"key": "val"},
            headers={"X-Custom": "hdr"},
        )
        assert str(err) == "test error"
        assert err.status_code == 418
        assert err.error_code == "TEAPOT"
        assert err.details == {"key": "val"}
        assert err.headers == {"X-Custom": "hdr"}

    def test_base_error_defaults(self) -> None:
        err = HybridAPIError("msg", status_code=500, error_code="ERR")
        assert err.details is None
        assert err.headers == {}


class TestBadRequestError:
    def test_defaults(self) -> None:
        err = BadRequestError("bad input")
        assert err.status_code == 400
        assert err.error_code == "INVALID_REQUEST"
        assert err.details is None

    def test_custom_code(self) -> None:
        err = BadRequestError("x", error_code="VALIDATION", details={"field": "a"})
        assert err.error_code == "VALIDATION"
        assert err.details == {"field": "a"}


class TestUnauthorizedError:
    def test_defaults(self) -> None:
        err = UnauthorizedError()
        assert err.status_code == 401
        assert err.error_code == "UNAUTHORIZED"
        assert str(err) == "Authentication required"


class TestRequestTimeoutError:
    def test_defaults(self) -> None:
        err = RequestTimeoutError("timed out")
        assert err.status_code == 408
        assert err.error_code == "REQUEST_TIMEOUT"


class TestRateLimitError:
    def test_defaults(self) -> None:
        err = RateLimitError()
        assert err.status_code == 429
        assert err.error_code == "RATE_LIMITED"
        assert err.headers == {}

    def test_retry_after(self) -> None:
        err = RateLimitError(retry_after=30)
        assert err.headers["Retry-After"] == "30"


class TestServiceUnavailableError:
    def test_defaults(self) -> None:
        err = ServiceUnavailableError()
        assert err.status_code == 503
        assert err.error_code == "SERVICE_UNAVAILABLE"
        assert err.headers == {}

    def test_retry_after(self) -> None:
        err = ServiceUnavailableError(retry_after=60)
        assert err.headers["Retry-After"] == "60"


class TestServerMisconfigurationError:
    def test_detail_is_kept_off_the_message(self, caplog) -> None:
        import logging

        from traigent.wrapper.errors import ServerMisconfigurationError

        with caplog.at_level(logging.ERROR):
            err = ServerMisconfigurationError("handler missing")
        assert err.detail == "handler missing"
        assert str(err) == "Internal server error"
        assert "handler missing" not in repr(err.details)
        # The constructor stores only; logging is _misconfigured's job.
        assert "handler missing" not in caplog.text
        assert ServerMisconfigurationError().detail is None

    def test_misconfigured_helper_logs_exactly_once(self, caplog) -> None:
        import logging

        from traigent.wrapper.errors import ServerMisconfigurationError
        from traigent.wrapper.service import _misconfigured

        with caplog.at_level(logging.ERROR):
            err = _misconfigured("handler missing")
        assert isinstance(err, ServerMisconfigurationError)
        assert err.detail == "handler missing"
        assert caplog.text.count("handler missing") == 1

    def test_pickle_and_copy_round_trip(self, caplog) -> None:
        import copy
        import logging
        import pickle

        from traigent.wrapper.service import _misconfigured

        with caplog.at_level(logging.ERROR):
            err = _misconfigured("why")
        assert caplog.text.count("why") == 1
        with caplog.at_level(logging.ERROR):
            clones = (pickle.loads(pickle.dumps(err)), copy.copy(err))
        assert caplog.text.count("why") == 1  # round trips log nothing extra
        for clone in clones:
            from traigent.wrapper.errors import ServerMisconfigurationError

            assert isinstance(clone, ServerMisconfigurationError)
            assert clone.status_code == 500
            assert clone.error_code == "INTERNAL_ERROR"
            assert clone.detail == "why"
            assert str(clone) == "Internal server error"
