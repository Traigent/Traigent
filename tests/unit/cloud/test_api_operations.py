"""Unit tests for API operations module."""

import hashlib
import json
from unittest.mock import AsyncMock, Mock, patch

import pytest

from traigent.cloud import content_less as content_less_session
from traigent.cloud.api_key_manager import APIKeyManager
from traigent.cloud.api_operations import (
    _JSON_CONTENT_TYPE,
    AIOHTTP_AVAILABLE,
    ApiOperations,
    _typed_configuration_space,
)
from traigent.cloud.auth import (
    AuthCredentials,
    AuthManager,
    AuthMode,
)
from traigent.cloud.client import (
    CloudRemoteExecutionUnavailableError,
    CloudServiceError,
)
from traigent.cloud.models import (
    AgentExecutionRequest,
    AgentOptimizationRequest,
    NextTrialRequest,
    SessionCreationRequest,
    TrialResultSubmission,
)
from traigent.utils.wire_text import WIRE_ERROR_CODES

# SDK #2033: opt into the connected/backend code paths (see pyproject markers).
pytestmark = pytest.mark.backend_online


class TestApiOperationsInit:
    """Test ApiOperations initialization."""

    def test_init_with_client(self):
        """Test initialization with a client."""
        mock_client = Mock()
        ops = ApiOperations(mock_client)
        assert ops.client is mock_client


class TestValidateAndSanitizeUrl:
    """Test URL validation and sanitization."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    def test_empty_url_raises(self):
        """Test that empty URL raises ValueError."""
        with pytest.raises(ValueError, match="URL cannot be empty"):
            self.ops.validate_and_sanitize_url("")

    def test_invalid_scheme_raises(self):
        """Test that invalid scheme raises ValueError."""
        with pytest.raises(ValueError, match="URL scheme must be one of"):
            self.ops.validate_and_sanitize_url("ftp://example.com")

    def test_no_host_raises(self):
        """Test that URL without host raises ValueError."""
        with pytest.raises(ValueError, match="URL must have a valid host"):
            self.ops.validate_and_sanitize_url("http://")

    def test_valid_https_url(self):
        """Test valid HTTPS URL passes validation."""
        url = "https://api.example.com/v1"
        result = self.ops.validate_and_sanitize_url(url)
        assert result == "https://api.example.com/v1"

    def test_valid_http_url(self):
        """Test valid HTTP URL passes validation."""
        url = "http://api.example.com/v1"
        result = self.ops.validate_and_sanitize_url(url)
        assert result == "http://api.example.com/v1"

    def test_localhost_url_allowed(self):
        """Test localhost URL is allowed."""
        url = "http://localhost:8000/api"
        result = self.ops.validate_and_sanitize_url(url)
        assert result == "http://localhost:8000/api"

    def test_127_0_0_1_url_allowed(self):
        """Test 127.0.0.1 URL is allowed."""
        url = "http://127.0.0.1:8000/api"
        result = self.ops.validate_and_sanitize_url(url)
        assert result == "http://127.0.0.1:8000/api"

    def test_private_ip_192_168_logs_warning(self):
        """Test that private IP logs warning but is allowed."""
        url = "http://192.168.1.1:8000/api"
        result = self.ops.validate_and_sanitize_url(url)
        assert result == "http://192.168.1.1:8000/api"

    def test_private_ip_10_logs_warning(self):
        """Test that private IP 10.x logs warning but is allowed."""
        url = "http://10.0.0.1:8000/api"
        result = self.ops.validate_and_sanitize_url(url)
        assert result == "http://10.0.0.1:8000/api"

    def test_url_with_query_preserved(self):
        """Test that query parameters are preserved."""
        url = "https://api.example.com/v1?key=value"
        result = self.ops.validate_and_sanitize_url(url)
        assert result == "https://api.example.com/v1?key=value"

    def test_trailing_slash_stripped(self):
        """Test that trailing slash is stripped."""
        url = "https://api.example.com/v1/"
        result = self.ops.validate_and_sanitize_url(url)
        assert result == "https://api.example.com/v1"

    def test_fragment_stripped(self):
        """Test that fragment is stripped."""
        url = "https://api.example.com/v1#section"
        result = self.ops.validate_and_sanitize_url(url)
        assert result == "https://api.example.com/v1"


class TestMapToBackendStatus:
    """Test status mapping (issue #1302 — run-lifecycle wire vocab).

    Offline producer witness: these assert ``map_to_backend_status`` emits ONLY
    backend-canonical run-lifecycle members and NEVER the session-lifecycle
    ACTIVE / CREATED on the experiment-run / configuration-run status PUT path.
    They FAIL against the pre-#1302 mapper which emitted ACTIVE / CREATED.
    """

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    def test_pending_maps_to_pending(self):
        """pending -> PENDING (was ACTIVE before #1302)."""
        assert self.ops.map_to_backend_status("pending") == "PENDING"

    def test_running_maps_to_running(self):
        """running -> RUNNING (was ACTIVE before #1302)."""
        assert self.ops.map_to_backend_status("running") == "RUNNING"

    def test_in_progress_maps_to_running(self):
        """in_progress -> RUNNING (was ACTIVE before #1302)."""
        assert self.ops.map_to_backend_status("in_progress") == "RUNNING"

    def test_not_started_maps_to_not_started(self):
        """not_started -> NOT_STARTED (was CREATED before #1302)."""
        assert self.ops.map_to_backend_status("not_started") == "NOT_STARTED"

    def test_completed_maps_to_completed(self):
        """Test completed maps to COMPLETED."""
        assert self.ops.map_to_backend_status("completed") == "COMPLETED"

    def test_failed_maps_to_failed(self):
        """Test failed maps to FAILED."""
        assert self.ops.map_to_backend_status("failed") == "FAILED"

    def test_cancelled_maps_to_cancelled(self):
        """Test cancelled maps to CANCELLED."""
        assert self.ops.map_to_backend_status("cancelled") == "CANCELLED"

    def test_never_emits_session_lifecycle_vocab_for_experiment_runs(self):
        """No SDK in-flight status maps to the session-lifecycle ACTIVE/CREATED.

        This is the core #1302 regression: in-flight states (pending/running/
        not_started) must persist on the run PUT path, which they cannot if the
        SDK emits ACTIVE/CREATED (backend 400-rejects those).
        """
        from traigent.cloud.api_operations import EXPERIMENT_RUN_WIRE_STATUSES

        forbidden = {"ACTIVE", "CREATED"}
        for sdk_status in [
            "pending",
            "running",
            "in_progress",
            "not_started",
            "completed",
            "failed",
            "cancelled",
            "pruned",
        ]:
            mapped = self.ops.map_to_backend_status(
                sdk_status, endpoint="experiment_run"
            )
            message = (
                f"{sdk_status!r} mapped to forbidden session-lifecycle value {mapped!r}"
            )
            assert mapped not in forbidden, message
            assert mapped in EXPERIMENT_RUN_WIRE_STATUSES

    def test_config_run_vocab_for_config_endpoint(self):
        """Every config-run mapping is a member of CONFIGURATION_RUN_WIRE_STATUSES."""
        from traigent.cloud.api_operations import CONFIGURATION_RUN_WIRE_STATUSES

        for sdk_status in [
            "not_started",
            "running",
            "in_progress",
            "completed",
            "failed",
            "cancelled",
            "pruned",
        ]:
            mapped = self.ops.map_to_backend_status(sdk_status, endpoint="config_run")
            assert mapped not in {"ACTIVE", "CREATED"}
            assert mapped in CONFIGURATION_RUN_WIRE_STATUSES

    def test_pruned_preserved_for_config_runs(self):
        """pruned -> PRUNED for config-runs (they accept PRUNED)."""
        assert (
            self.ops.map_to_backend_status("pruned", endpoint="config_run") == "PRUNED"
        )

    def test_pruned_folds_to_unknown_for_experiment_runs(self):
        """pruned -> UNKNOWN for experiment-runs (no PRUNED member).

        Must NOT emit PRUNED on the experiment-run endpoint, and must NOT claim
        COMPLETED — a pruned run is not a successful completion, so emitting
        COMPLETED would be fake completion. UNKNOWN is the honest neutral fold.
        """
        assert (
            self.ops.map_to_backend_status("pruned", endpoint="experiment_run")
            == "UNKNOWN"
        )

    def test_uppercase_status_preserved(self):
        """Already-canonical wire values pass through (case-insensitive)."""
        assert self.ops.map_to_backend_status("COMPLETED") == "COMPLETED"
        assert self.ops.map_to_backend_status("FAILED") == "FAILED"
        assert self.ops.map_to_backend_status("RUNNING") == "RUNNING"

    def test_unknown_status_falls_back_to_unknown_not_failed(self):
        """Unrecognized statuses fall back to UNKNOWN, never FAILED/CUSTOM.

        Pre-#1302 the gate defaulted unexpected statuses to FAILED (asserting
        failure on something we did not understand) and the mapper uppercased
        arbitrary strings into invalid backend members.
        """
        assert self.ops.map_to_backend_status("custom") == "UNKNOWN"
        assert (
            self.ops.map_to_backend_status("custom", endpoint="config_run") == "UNKNOWN"
        )

    def test_paused_supported_for_experiment_runs_only(self):
        """paused -> PAUSED for experiment-runs; config-runs lack PAUSED."""
        assert (
            self.ops.map_to_backend_status("paused", endpoint="experiment_run")
            == "PAUSED"
        )
        # config-runs have no PAUSED member -> neutral fallback, not a 400.
        assert (
            self.ops.map_to_backend_status("paused", endpoint="config_run") == "UNKNOWN"
        )


class TestSanitizeErrorMessage:
    """Test error message sanitization."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    def test_none_returns_none(self):
        """Test None input returns None."""
        assert self.ops.sanitize_error_message(None) is None

    def test_empty_string_returns_none(self):
        """Test empty string returns None."""
        assert self.ops.sanitize_error_message("") is None

    @pytest.mark.parametrize(
        ("msg", "leaked"),
        [
            ("Error with api_key=example-key-1234", "example-key-1234"),
            ("Invalid token: eyJhbGciOiJIUzI1NiJ9", "eyJhbGciOiJIUzI1NiJ9"),
            ("password=secret123", "secret123"),
            ("Error in /home/username/secret/file.py", "username"),
            ("Error in /Users/username/secret/file.py", "username"),
            ("auth failed: Authorization: Bearer abc123tokenvalue", "abc123tokenvalue"),
            ("header Authorization: Basic dXNlcjpwYXNz sent", "dXNlcjpwYXNz"),
            ("connect password='hunter2' failed", "hunter2"),
            ("client_secret=abcdef123", "abcdef123"),
            (r"Error in C:\Users\alice\proj\file.py", "alice"),
            (r"open C:\Users\alice\a\b.py failed", "alice"),
        ],
    )
    def test_error_text_never_sent_only_closed_code(self, msg, leaked):
        """#2241: the wire carries a member of the closed list, never the text."""
        result = self.ops.sanitize_error_message(msg)
        assert result in WIRE_ERROR_CODES
        assert leaked not in result

    def test_canary_in_exception_text_never_reaches_wire_value(self):
        canary = "CANARY_PROMPT_TEXT_zz91 and the model replied CANARY_REPLY_zz92"
        result = self.ops.sanitize_error_message(f"ValueError: {canary}")
        assert result == "trial_failed"
        assert "CANARY" not in result

    @pytest.mark.parametrize(
        ("msg", "code"),
        [
            ("No examples succeeded (3 failed)", "no_examples_succeeded"),
            ("Trial cancelled: cost limit reached", "trial_cancelled"),
            ("trial_pruned", "trial_pruned"),
            ("Rate limit hit for model x", "vendor_rate_limit"),
            ("insufficient_quota", "vendor_quota_exhausted"),
        ],
    )
    def test_known_failures_map_to_specific_codes(self, msg, code):
        assert self.ops.sanitize_error_message(msg) == code

    def test_windows_user_path_with_space_in_name(self):
        result = self.ops.sanitize_error_message(
            r"C:\Users\John Smith\data.csv not found"
        )
        assert "John" not in result
        assert "Smith" not in result
        assert result in WIRE_ERROR_CODES

    def test_sentence_without_path_untouched(self):
        msg = "The Users table is missing a column named John"
        assert self.ops.sanitize_error_message(msg) in WIRE_ERROR_CODES

    @pytest.mark.parametrize(
        "msg",
        [
            "invalid password",
            "invalid password for user",
            "Token expired, please retry",
            "secret not found in vault",
            "Authorization failed",
            "bearer of bad news",
            r"Error in C:\Program Files\App\x.py",
        ],
    )
    def test_ordinary_text_not_over_redacted(self, msg):
        result = self.ops.sanitize_error_message(msg)
        assert result in WIRE_ERROR_CODES

    @pytest.mark.parametrize(
        ("msg", "leaked"),
        [
            ('password="a\\"b-tail" x', "b-tail"),
            ("connect password='unterminated-secret", "unterminated-secret"),
            ("mail pw=abc12345 x", "abc12345"),
            ("Cookie: sid=abc123; other=zzz999", "zzz999"),
            ("Set-Cookie: sid=abc123", "abc123"),
            ("url https://user:s3cretpass@host/x", "s3cretpass"),
            ("x-api-key: abc123token", "abc123token"),
            ("Proxy-Authorization: Basic Zm9vYmFy", "Zm9vYmFy"),
            ("key AKIAABCDEFGHIJKLMNOP leaked", "AKIAABCDEFGHIJKLMNOP"),
            ('{"Authorization": "Basic dXNlcjpwYXNz"}', "dXNlcjpwYXNz"),
            ("{'Authorization': 'Bearer abc123xyz'}", "abc123xyz"),
            ('{"Cookie": "sid=abc123"}', "abc123"),
            ("password=alpha;private-tail", "private-tail"),
            ("password=alpha,private-tail", "private-tail"),
            ('Cookie: sid="alpha"; other=bravo', "bravo"),
            ('Cookie: sid="alpha"; other=bravo', "alpha"),
            ("password=alpha)private-tail", "private-tail"),
            ("password=alpha}private-tail", "private-tail"),
            ("authentication rejected: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
            (r"C:\Users\Juan Carlos de la Cruz\file.txt", "Carlos"),
            ("bAsIc dXNlcjpwYXNz", "dXNlcjpwYXNz"),
            ("basic ajppajppajpp", "ajppajppajpp"),
            ("auth failed: BASIC ajppajppajpp rejected", "ajppajppajpp"),
            ("password=o'connor", "connor"),
            ("https://private-token:password=abc123@host/path", "private-token"),
            ("password=alpha]private-tail", "private-tail"),
            ('password="hunter2\\', "hunter2"),
            ("api_key_value=abc123", "abc123"),
            ("password_value=hunter2", "hunter2"),
            ("https://private-token@host/path", "private-token"),
            ("https://alice:pw1@host/path", "alice"),
            ("open /home/alice@example.com/file.py", "alice"),
        ],
    )
    def test_more_secret_shapes_redacted(self, msg, leaked):
        result = self.ops.sanitize_error_message(msg)
        assert leaked not in result
        assert result in WIRE_ERROR_CODES

    def test_basic_token_cut_by_input_cap_is_redacted(self):
        msg = " basic " + "ajpp" * 1025
        assert "ajpp" not in self.ops.sanitize_error_message(msg)

    def test_basic_credential_cut_to_few_chars_at_cap_edge_is_redacted(self):
        msg = "Authorization: " + "x" * 4067 + "\nBasic " + "ajpp" * 100
        out = self.ops.sanitize_error_message(msg)
        assert "ajp" not in out
        assert out in WIRE_ERROR_CODES

    def test_basic_prose_before_long_text_is_unchanged(self):
        msg = "basic usage of the API " + "x" * 5000
        assert self.ops.sanitize_error_message(msg) in WIRE_ERROR_CODES

    @pytest.mark.parametrize(
        "msg",
        [
            "HTTP 500 code 123456789 failed",
            "trace id 4111111111111111 failed",
            "user a@b.com not found",
            "max_tokens=100 exceeded",
            "Basic authentication required",
            "basic usage of the API",
            "basic example configuration",
        ],
    )
    def test_error_codes_and_ids_survive(self, msg):
        """#2241: numeric codes, ids and emails are not sent either; only the closed code is."""
        assert self.ops.sanitize_error_message(msg) in WIRE_ERROR_CODES

    def test_windows_path_keeps_text_after_username(self):
        result = self.ops.sanitize_error_message(
            r"C:\Users\alice: not found code E1234"
        )
        assert "alice" not in result
        assert result in WIRE_ERROR_CODES

    @pytest.mark.parametrize(
        ("msg", "leaked"),
        [
            ("Authorization: Negotiate YIIabc123xyz", "YIIabc123xyz"),
            (
                'Authorization: Digest username="alice", response="deadbeef"',
                "alice",
            ),
            (
                'Authorization: Digest username="alice", response="deadbeef"',
                "deadbeef",
            ),
            ('{"Authorization": "Negotiate YIIabc123xyz"}', "YIIabc123xyz"),
        ],
    )
    def test_full_authorization_value_redacted(self, msg, leaked):
        result = self.ops.sanitize_error_message(msg)
        assert leaked not in result
        assert result in WIRE_ERROR_CODES

    def test_credentials_cut_by_input_cap_are_redacted(self):
        msg = "https://alice:hunter2" + "x" * 5000 + "@host/path"
        result = self.ops.sanitize_error_message(msg)
        assert "hunter2" not in result
        assert "alice" not in result
        assert result in WIRE_ERROR_CODES

    def test_short_url_without_userinfo_survives(self):
        msg = "GET https://example.com"
        assert self.ops.sanitize_error_message(msg) in WIRE_ERROR_CODES

    @pytest.mark.parametrize(
        "text",
        ["a." * 50_000, "a" * 100_000, "password " * 20_000, "Bearer " * 20_000],
    )
    def test_pathological_input_is_fast(self, text):
        """No catastrophic backtracking: bounded input, linear patterns."""
        import time

        start = time.perf_counter()
        self.ops.sanitize_error_message(text)
        assert time.perf_counter() - start < 1.0

    def test_long_message_truncated(self):
        """Long text is never sent; the wire value is one closed code."""
        msg = "x" * 2000
        result = self.ops.sanitize_error_message(msg)
        assert result in WIRE_ERROR_CODES

    def test_normal_message_preserved(self):
        """Test normal message is preserved."""
        msg = "Normal error message"
        result = self.ops.sanitize_error_message(msg)
        assert result in WIRE_ERROR_CODES


class TestCreateTraigentSessionViaApi:
    """Test session creation via API."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={
                "Content-Type": _JSON_CONTENT_TYPE,
                "Authorization": "Bearer test",
            }
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_mock_mode_returns_local_ids(self):
        """Test offline mode returns local session IDs."""
        with patch(
            "traigent.cloud.api_operations.is_backend_offline", return_value=True
        ):
            request = SessionCreationRequest(
                function_name="test_func",
                configuration_space={"param": [1, 2, 3]},
                objectives=["maximize"],
                max_trials=10,
            )
            session_id, exp_id, run_id = await self.ops.create_traigent_session_via_api(
                request
            )
            assert "mock_session_" in session_id
            assert "mock_exp_" in exp_id
            assert "mock_run_" in run_id

    @pytest.mark.asyncio
    async def test_auth_error_on_create_propagates_as_authentication_error(self):
        """#1278: a 401/403 during session creation must reach the caller AS an
        AuthenticationError — NOT be demoted to a plain CloudServiceError by the
        generic ``except Exception`` ladder.

        Before the fix, AuthenticationError (raised by ``_handle_session_error``
        with the structured 403 detail) fell through to ``except Exception`` and
        was re-wrapped as CloudServiceError, so session_operations classified it
        SESSION_FAILED -> BACKEND_UNREACHABLE ("check your network/URL") instead
        of an auth/permission error. This test fails on the pre-fix ladder
        (raises CloudServiceError) and passes once the dedicated
        ``except AuthenticationError: raise`` clause is in place.
        """
        from traigent.cloud.auth import AuthenticationError

        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"param": [1, 2, 3]},
            objectives=["maximize"],
            max_trials=10,
        )
        # Simulate the 403 path: _post_session_creation -> _handle_session_error
        # raises AuthenticationError carrying the structured detail.
        with (
            patch(
                "traigent.cloud.api_operations.is_backend_offline",
                return_value=False,
            ),
            patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", True),
            patch.object(
                self.ops,
                "_post_session_creation",
                new=AsyncMock(
                    side_effect=AuthenticationError(
                        "Authentication failed: missing permission"
                    )
                ),
            ),
        ):
            with pytest.raises(AuthenticationError):
                await self.ops.create_traigent_session_via_api(request)


class TestQuotaRefusalSessionCreate:
    """#2550: a quota refusal must not trigger the legacy retry or be re-wrapped."""

    @pytest.mark.asyncio
    async def test_quota_refusal_skips_legacy_retry_and_keeps_detail(self, monkeypatch):
        from traigent.cloud.client import CloudServiceError
        from traigent.cloud.session_types import SessionCreationFailureDetail

        monkeypatch.setenv("TRAIGENT_SESSION_CONTRACT", "auto")
        client = Mock()
        client.auth_manager.augment_headers = AsyncMock(return_value={})
        ops = ApiOperations(client)
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"param": [1, 2, 3]},
            objectives=["maximize"],
            max_trials=10,
        )
        quota_exc = CloudServiceError("Session creation failed: HTTP 429")
        quota_exc.session_creation_failure = (
            SessionCreationFailureDetail.from_http_response(
                429, '{"error_code": "quota_exceeded"}'
            )
        )
        post = AsyncMock(side_effect=quota_exc)
        with (
            patch(
                "traigent.cloud.api_operations.is_backend_offline",
                return_value=False,
            ),
            patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", True),
            patch.object(ops, "_post_session_creation", new=post),
            patch.object(ops, "_is_governed_request", return_value=False),
        ):
            with pytest.raises(CloudServiceError) as info:
                await ops.create_traigent_session_via_api(request)

        assert info.value is quota_exc
        assert post.await_count == 1  # no legacy-contract retry


class TestClosedRefusalSessionCreate:
    """SDK-52: a closed backend refusal must not trigger the legacy retry."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "code",
        [
            "typed_storage_mapping_unavailable",
            "director_tokens_required",
            "director_opaque_ids_required",
            "content_identity_keys_unavailable",
        ],
    )
    async def test_closed_refusal_skips_legacy_retry_and_keeps_detail(
        self, monkeypatch, code
    ):
        from traigent.cloud.client import CloudServiceError
        from traigent.cloud.session_types import SessionCreationFailureDetail

        monkeypatch.setenv("TRAIGENT_SESSION_CONTRACT", "auto")
        client = Mock()
        client.auth_manager.augment_headers = AsyncMock(return_value={})
        ops = ApiOperations(client)
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"param": [1, 2, 3]},
            objectives=["maximize"],
            max_trials=10,
        )
        refusal_exc = CloudServiceError("Session creation failed: HTTP 503")
        refusal_exc.session_creation_failure = (
            SessionCreationFailureDetail.from_http_response(
                503, f'{{"error_code": "{code}"}}'
            )
        )
        post = AsyncMock(side_effect=refusal_exc)
        with (
            patch(
                "traigent.cloud.api_operations.is_backend_offline",
                return_value=False,
            ),
            patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", True),
            patch.object(ops, "_post_session_creation", new=post),
            patch.object(ops, "_is_governed_request", return_value=False),
        ):
            with pytest.raises(CloudServiceError) as info:
                await ops.create_traigent_session_via_api(request)

        assert info.value is refusal_exc
        assert post.await_count == 1  # no legacy-contract retry


class TestResolveMaxTrials:
    """Test _resolve_max_trials method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    def test_none_max_trials_returns_default(self):
        """Test None max_trials returns default 10."""
        request = Mock()
        request.max_trials = None
        result = self.ops._resolve_max_trials(request)
        assert result == 10

    def test_explicit_max_trials_preserved(self):
        """Test explicit max_trials is preserved."""
        request = Mock()
        request.max_trials = 50
        result = self.ops._resolve_max_trials(request)
        assert result == 50


class TestBuildSessionPayload:
    """Test _build_session_payload method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    def test_basic_payload_is_typed_since_phase8(self):
        """The default contract is the TYPED shape (Phase 8) — the legacy
        problem_statement/search_space shape survives only behind
        TRAIGENT_SESSION_CONTRACT=legacy (see the legacy test below)."""
        request = Mock()
        request.function_name = "test_func"
        request.metadata = None
        request.dataset_metadata = {"size": 100}
        request.configuration_space = {"param": [1, 2, 3]}
        request.objectives = ["accuracy"]
        request.promotion_policy = None
        request.tvl_governance = None
        request.smart_pruning = None

        payload = self.ops._build_session_payload(request, 10)

        assert payload["function_name"] == "test_func"
        # DELIBERATELY EVOLVED (live composites-E2E finding): the shorthand
        # list form now normalizes to the typed contract the backend's typed
        # path actually accepts — the verbatim pass-through 400'd on every
        # decorator call with bare-list spaces.
        assert payload["configuration_space"] == {
            "param": {"type": "categorical", "choices": [1, 2, 3]}
        }
        assert payload["objectives"] == [
            {"name": "accuracy", "orientation": "maximize"}
        ]
        assert payload["max_trials"] == 10
        assert "problem_statement" not in payload

    def test_legacy_payload_behind_contract_flag(self, monkeypatch):
        monkeypatch.setenv("TRAIGENT_SESSION_CONTRACT", "legacy")
        request = Mock()
        request.function_name = "test_func"
        request.metadata = None
        request.dataset_metadata = {"size": 100}
        request.configuration_space = {"param": [1, 2, 3]}
        request.objectives = ["maximize"]
        request.promotion_policy = None
        request.tvl_governance = None
        request.smart_pruning = None

        payload = self.ops._build_session_payload(request, 10)

        assert payload["problem_statement"] == "test_func"
        assert payload["dataset"]["metadata"] == {"size": 100}
        assert payload["search_space"] == {"param": [1, 2, 3]}
        assert payload["optimization_config"]["max_trials"] == 10
        assert payload["optimization_config"]["optimization_goal"] == "maximize"

    def test_payload_with_metadata(self):
        """Test payload with metadata."""
        request = Mock()
        request.function_name = "test_func"
        request.metadata = {"evaluation_set": "train", "custom_key": "value"}
        request.dataset_metadata = {}
        request.configuration_space = {}
        request.objectives = []
        # bare Mock auto-attributes must not reach the policy serializer
        request.promotion_policy = None
        request.tvl_governance = None
        request.smart_pruning = None

        payload = self.ops._build_session_payload(request, 20)

        assert payload["metadata"]["evaluation_set"] == "train"
        assert payload["metadata"]["custom_key"] == "value"
        assert payload["metadata"]["function_name"] == "test_func"

    def test_payload_empty_objectives(self, monkeypatch):
        """Legacy contract: empty objectives fall back to the maximize goal."""
        monkeypatch.setenv("TRAIGENT_SESSION_CONTRACT", "legacy")
        request = Mock()
        request.function_name = "test_func"
        request.metadata = None
        request.dataset_metadata = {}
        request.configuration_space = {}
        request.objectives = []
        request.promotion_policy = None
        request.tvl_governance = None
        request.smart_pruning = None

        payload = self.ops._build_session_payload(request, 10)

        assert payload["optimization_config"]["optimization_goal"] == "maximize"

    def test_weighted_objective_schema_payload_preserves_dict_objectives(self):
        """ObjectiveSchema-derived objectives keep weights on the typed wire path."""
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"model": ["fast", "accurate"]},
            dataset_metadata={"size": 3},
            objectives=[
                {"name": "accuracy", "orientation": "maximize", "weight": 0.7},
                {"name": "cost", "orientation": "minimize", "weight": 0.2},
                {"name": "latency", "orientation": "minimize", "weight": 0.1},
            ],
            max_trials=10,
        )

        payload = self.ops._build_session_payload(request, 10)

        assert payload["objectives"] == [
            {"name": "accuracy", "orientation": "maximize", "weight": 0.7},
            {"name": "cost", "orientation": "minimize", "weight": 0.2},
            {"name": "latency", "orientation": "minimize", "weight": 0.1},
        ]

    def test_plain_string_objective_payload_gains_canonical_directions(self):
        """SDK-owned shorthand names are normalized to typed declarations."""
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"model": ["fast", "accurate"]},
            dataset_metadata={"size": 3},
            objectives=["accuracy", "cost", "latency"],
            max_trials=10,
        )

        payload = self.ops._build_session_payload(request, 10)

        assert payload["objectives"] == [
            {"name": "accuracy", "orientation": "maximize"},
            {"name": "cost", "orientation": "minimize"},
            {"name": "latency", "orientation": "minimize"},
        ]

    def test_weighted_objective_schema_payload_is_json_serializable(self):
        """ObjectiveSchema-derived weighted objective payloads encode as JSON."""
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"model": ["fast", "accurate"]},
            dataset_metadata={"size": 3},
            objectives=[
                {"name": "accuracy", "orientation": "maximize", "weight": 0.7},
                {"name": "cost", "orientation": "minimize", "weight": 0.2},
                {"name": "latency", "orientation": "minimize", "weight": 0.1},
            ],
            max_trials=10,
        )

        payload = self.ops._build_session_payload(request, 10)

        json.dumps(payload)

    def test_default_config_present_on_typed_payload(self):
        """Traigent#1723 (g1:F2): a declared default_config crosses the typed
        session-create wire instead of being dropped (backend warm-start seed
        projection needs it)."""
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"model": ["fast", "accurate"]},
            dataset_metadata={"size": 3},
            objectives=["accuracy"],
            default_config={"model": "fast", "temperature": 0.2},
            max_trials=10,
        )

        payload = self.ops._build_session_payload(request, 10)

        assert payload["default_config"] == {"model": "fast", "temperature": 0.2}
        json.dumps(payload)

    def test_default_config_absent_when_none_on_typed_payload(self):
        """Backward compatible: omit the key entirely rather than sending null
        when no default_config was declared."""
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"model": ["fast", "accurate"]},
            dataset_metadata={"size": 3},
            objectives=["accuracy"],
            max_trials=10,
        )

        payload = self.ops._build_session_payload(request, 10)

        assert "default_config" not in payload

    def test_default_config_present_on_legacy_payload(self, monkeypatch):
        """The legacy contract shape must also forward default_config rather
        than silently dropping it (parity with warm_start_from/smart_pruning)."""
        monkeypatch.setenv("TRAIGENT_SESSION_CONTRACT", "legacy")
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"model": ["fast", "accurate"]},
            dataset_metadata={"size": 3},
            objectives=["maximize"],
            default_config={"model": "fast"},
            max_trials=10,
        )

        payload = self.ops._build_session_payload(request, 10)

        assert payload["default_config"] == {"model": "fast"}

    def test_default_config_absent_when_none_on_legacy_payload(self, monkeypatch):
        monkeypatch.setenv("TRAIGENT_SESSION_CONTRACT", "legacy")
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"model": ["fast", "accurate"]},
            dataset_metadata={"size": 3},
            objectives=["maximize"],
            max_trials=10,
        )

        payload = self.ops._build_session_payload(request, 10)

        assert "default_config" not in payload


class TestBuildConnector:
    """Test _build_connector method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    def test_returns_none(self):
        """Test returns None (no custom connector)."""
        result = self.ops._build_connector()
        assert result is None


class TestHandleSessionError:
    """Test _handle_session_error method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    def test_401_raises_authentication_error(self):
        """Test 401 error raises AuthenticationError."""
        from traigent.cloud.auth import AuthenticationError

        with pytest.raises(AuthenticationError, match="Authentication failed"):
            self.ops._handle_session_error(401, "Unauthorized")

    def test_403_raises_authentication_error(self):
        """Test 403 error raises AuthenticationError."""
        from traigent.cloud.auth import AuthenticationError

        with pytest.raises(AuthenticationError, match="Authentication failed") as exc:
            self.ops._handle_session_error(
                403,
                '{"success":false,"error_code":"INSUFFICIENT_PERMISSIONS",'
                '"message":"Missing required permissions: experiment.write",'
                '"details":{"missing_permissions":["experiment.write"]}}',
            )

        detail = exc.value.session_creation_failure
        assert detail.error_code == "INSUFFICIENT_PERMISSIONS"
        assert detail.message == "Missing required permissions: experiment.write"
        assert detail.missing_permissions == ("experiment.write",)

    def test_500_error_raises_cloud_service_error(self):
        """Test 500 error raises CloudServiceError."""
        with pytest.raises(CloudServiceError, match="Backend HTTP 500"):
            self.ops._handle_session_error(500, "Internal Server Error")

    def test_503_error_raises_cloud_service_error(self):
        """Test 503 error raises CloudServiceError."""
        with pytest.raises(CloudServiceError, match="Backend HTTP 503"):
            self.ops._handle_session_error(503, "Service Unavailable")

    def test_502_error_raises_cloud_service_error(self):
        """Test 502 error raises CloudServiceError."""
        with pytest.raises(CloudServiceError, match="Backend HTTP 502"):
            self.ops._handle_session_error(502, "Bad Gateway")

    def test_504_error_raises_cloud_service_error(self):
        """Test 504 error raises CloudServiceError."""
        with pytest.raises(CloudServiceError, match="Backend HTTP 504"):
            self.ops._handle_session_error(504, "Gateway Timeout")

    def test_other_error_raises_cloud_service_error(self):
        """Test other errors raise CloudServiceError."""
        with pytest.raises(CloudServiceError, match="Session creation failed") as exc:
            self.ops._handle_session_error(400, "Bad Request")

        detail = exc.value.session_creation_failure
        assert detail.status_code == 400
        assert detail.raw_body == "Bad Request"


class TestHandleClientError:
    """Test _handle_client_error method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    def test_raises_cloud_service_error(self):
        """Test raises CloudServiceError with network error message."""
        error = OSError("Connection failed")
        with pytest.raises(CloudServiceError, match="Network error"):
            self.ops._handle_client_error(error)


class TestHandleGenericSessionException:
    """Test _handle_generic_session_exception method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    def test_any_error_raises_cloud_service_error(self):
        """Test any error raises CloudServiceError (no string matching)."""
        error = Exception("HTTP 500 Internal Server Error")
        with pytest.raises(CloudServiceError, match="Session creation failed"):
            self.ops._handle_generic_session_exception(error)

    def test_connection_error_raises_cloud_service_error(self):
        """Test connection errors raise CloudServiceError."""
        error = Exception("Connection refused by server")
        with pytest.raises(CloudServiceError, match="Session creation failed"):
            self.ops._handle_generic_session_exception(error)


class TestUpdateConfigRunStatus:
    """Test update_config_run_status method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_aiohttp_not_available_returns_false(self):
        """Test returns False when aiohttp not available."""
        with patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", False):
            result = await self.ops.update_config_run_status("config_123", "COMPLETED")
            assert result is False


class TestUpdateConfigRunMeasures:
    """Test update_config_run_measures method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_aiohttp_not_available_returns_false(self):
        """Test returns False when aiohttp not available."""
        with patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", False):
            result = await self.ops.update_config_run_measures(
                "config_123", {"accuracy": 0.95}
            )
            assert result is False

    @pytest.mark.asyncio
    async def test_empty_metrics_returns_false(self):
        """Test returns False when metrics is empty."""
        result = await self.ops.update_config_run_measures("config_123", {})
        assert result is False


class TestConfigRunWriteUrls:
    """Configuration-run writes go to the project-scoped path, or fail closed."""

    @staticmethod
    def _ops(project_id: str | None) -> tuple[ApiOperations, Mock]:
        mock_client = Mock()
        mock_client.project_id = project_id
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        response = AsyncMock()
        response.status = 200
        session = AsyncMock()
        session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=response), __aexit__=AsyncMock()
            )
        )
        return ApiOperations(mock_client), session

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("project_id", "project_segment"),
        [("proj_1", "proj_1"), ("my proj/x", "my%20proj%2Fx")],
    )
    async def test_status_and_measures_urls(self, project_id, project_segment):
        ops, session = self._ops(project_id)
        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()
            assert await ops.update_config_run_status("run_1", "COMPLETED") is True
            assert await ops.update_config_run_measures("run_1", {"accuracy": 0.9})
        base = f"https://api.example.com/projects/{project_segment}"
        urls = [c.args[0] for c in session.put.call_args_list]
        assert urls == [
            f"{base}/configuration-runs/run_1/status",
            f"{base}/configuration-runs/run_1/measurement",
        ]

    @pytest.mark.asyncio
    async def test_no_project_fails_closed(self, monkeypatch):
        monkeypatch.delenv("TRAIGENT_PROJECT_ID", raising=False)
        ops, session = self._ops(None)
        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()
            assert await ops.update_config_run_status("run_1", "COMPLETED") is False
            assert (
                await ops.update_config_run_measures("run_1", {"accuracy": 0.9})
                is False
            )
        session.put.assert_not_called()


class TestUpdateExperimentRunStatusOnCompletion:
    """Test update_experiment_run_status_on_completion method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_aiohttp_not_available_returns_early(self):
        """Test returns early when aiohttp not available."""
        with patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", False):
            # Should not raise
            await self.ops.update_experiment_run_status_on_completion(
                "run_123", "completed"
            )


class TestCreateCloudSession:
    """Test create_cloud_session method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_raises_not_implemented(self):
        """Test remote cloud session creation fails closed."""
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"param": [1, 2, 3]},
            objectives=["maximize"],
            max_trials=10,
            billing_tier="standard",
        )
        with pytest.raises(CloudRemoteExecutionUnavailableError, match="use hybrid"):
            await self.ops.create_cloud_session(request)


class TestGetCloudTrialSuggestion:
    """Test get_cloud_trial_suggestion method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_raises_not_implemented(self):
        """Test remote cloud trial suggestions fail closed."""
        request = NextTrialRequest(
            session_id="session_123",
            previous_results=None,
        )
        with pytest.raises(CloudServiceError, match="use hybrid"):
            await self.ops.get_cloud_trial_suggestion(request)


class TestSubmitCloudTrialResults:
    """Test submit_cloud_trial_results method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_raises_not_implemented(self):
        """Test remote cloud trial submission fails closed."""
        from traigent.cloud.models import TrialStatus

        submission = TrialResultSubmission(
            session_id="session_123",
            trial_id="trial_123",
            metrics={"accuracy": 0.95},
            duration=1.5,
            status=TrialStatus.COMPLETED,
        )
        with pytest.raises(CloudServiceError, match="use hybrid"):
            await self.ops.submit_cloud_trial_results(submission)


class TestSubmitAgentOptimization:
    """Test submit_agent_optimization method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_raises_not_implemented(self):
        """Test remote agent optimization fails closed."""
        agent_spec = Mock()
        agent_spec.name = "test_agent"
        request = AgentOptimizationRequest(
            agent_spec=agent_spec,
            dataset=Mock(),
            configuration_space={"param": [1, 2, 3]},
            objectives=["maximize"],
            max_trials=10,
        )
        with pytest.raises(CloudServiceError, match="use hybrid"):
            await self.ops.submit_agent_optimization(request)


class TestExecuteCloudAgent:
    """Test execute_cloud_agent method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_raises_not_implemented(self):
        """Test remote agent execution fails closed."""
        agent_spec = Mock()
        agent_spec.name = "test_agent"
        agent_spec.id = "agent_123"
        request = AgentExecutionRequest(
            agent_spec=agent_spec,
            input_data={"query": "test"},
        )
        with pytest.raises(CloudServiceError, match="use hybrid"):
            await self.ops.execute_cloud_agent(request)


class TestAiohttpPlaceholder:
    """Test aiohttp placeholder behavior when library is not available."""

    def test_placeholder_classes_exist(self):
        """Test placeholder classes exist when aiohttp not available."""
        if not AIOHTTP_AVAILABLE:
            from traigent.cloud.api_operations import aiohttp

            assert hasattr(aiohttp, "ClientConnectorError")
            assert hasattr(aiohttp, "ClientError")
            assert hasattr(aiohttp, "ClientTimeout")
            assert hasattr(aiohttp, "TCPConnector")
            assert hasattr(aiohttp, "ClientSession")


class TestConstants:
    """Test module constants."""

    def test_json_content_type(self):
        """Test JSON content type constant."""
        assert _JSON_CONTENT_TYPE == "application/json"


class TestAiohttpNotAvailable:
    """Test behavior when aiohttp is not available."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_create_session_without_aiohttp_fails_closed(self):
        """Test session creation fails closed when aiohttp is unavailable."""
        with (
            patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", False),
            patch(
                "traigent.cloud.api_operations.is_backend_offline", return_value=False
            ),
        ):
            request = SessionCreationRequest(
                function_name="test_func",
                configuration_space={"param": [1, 2, 3]},
                objectives=["maximize"],
                max_trials=10,
            )
            with pytest.raises(CloudServiceError, match="aiohttp is required"):
                await self.ops.create_traigent_session_via_api(request)


class TestHandleConnectorError:
    """Test _handle_connector_error method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    def test_raises_cloud_service_error(self):
        """Test connector error raises CloudServiceError."""
        error = OSError("Connection failed")
        with pytest.raises(CloudServiceError, match="Backend unavailable"):
            self.ops._handle_connector_error(error)

    def test_logs_at_debug_only(self, caplog):
        """Test connector error logs at DEBUG, not WARNING."""
        import logging

        error = OSError("Connection failed to api.example.com")
        with (
            caplog.at_level(logging.DEBUG),
            pytest.raises(CloudServiceError),
        ):
            self.ops._handle_connector_error(error)

        # Should only have DEBUG records, no WARNING
        warning_records = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warning_records) == 0


class TestPostSessionCreation:
    """Test _post_session_creation method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_successful_session_creation(self):
        """Test successful session creation returns IDs."""
        mock_response = AsyncMock()
        mock_response.status = 201
        mock_response.json = AsyncMock(
            return_value={
                "session_id": "session_123",
                "metadata": {
                    "experiment_id": "exp_123",
                    "experiment_run_id": "run_123",
                },
            }
        )

        mock_session = AsyncMock()
        mock_session.post = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            session_id, exp_id, run_id = await self.ops._post_session_creation(
                payload={"test": "data"},
                headers={"Content-Type": "application/json"},
                connector=None,
            )
            assert session_id == "session_123"
            assert exp_id == "exp_123"
            assert run_id == "run_123"
            assert (
                mock_session.post.call_args.args[0]
                == "https://api.example.com/sessions"
            )


class TestIntermediateReport:
    """Test smart-pruning intermediate-report operation."""

    def setup_method(self):
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        mock_client.no_egress = False
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_successful_intermediate_report_posts_schema_payload(self):
        payload = {
            "session_id": "session_123",
            "trial_id": "trial_abc",
            "running_score": 0.75,
            "examples_attempted": 3,
            "partial_cost_usd": 0.03,
            "objective_name": "accuracy",
        }
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(
            return_value={"prune": True, "prune_reason": "below threshold"}
        )

        mock_session = AsyncMock()
        mock_session.post = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response),
                __aexit__=AsyncMock(),
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            decision = await self.ops.report_intermediate_progress(payload)

        assert decision == {"prune": True, "prune_reason": "below threshold"}
        assert (
            mock_session.post.call_args.args[0]
            == "https://api.example.com/sessions/session_123/intermediate-report"
        )
        assert mock_session.post.call_args.kwargs["json"] == payload

    @pytest.mark.asyncio
    async def test_intermediate_report_rejects_extra_payload_field(self):
        payload = {
            "session_id": "session_123",
            "trial_id": "trial_abc",
            "running_score": 0.75,
            "examples_attempted": 3,
            "output": "must-not-egress",
        }

        with pytest.raises(ValueError, match="intermediate report.*output"):
            await self.ops.report_intermediate_progress(payload)

    @pytest.mark.asyncio
    async def test_offline_intermediate_report_skips_without_post(self, monkeypatch):
        monkeypatch.setenv("TRAIGENT_OFFLINE_MODE", "true")
        payload = {
            "session_id": "session_123",
            "trial_id": "trial_abc",
            "running_score": 0.75,
            "examples_attempted": 3,
        }

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            decision = await self.ops.report_intermediate_progress(payload)

        assert decision == {"prune": False, "prune_reason": None}
        mock_aiohttp.ClientSession.assert_not_called()


class TestParseSessionResponse:
    """Test _parse_session_response method."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_parse_response_with_all_ids(self):
        """Test parsing response with all IDs present."""
        mock_response = AsyncMock()
        mock_response.json = AsyncMock(
            return_value={
                "session_id": "session_123",
                "metadata": {
                    "experiment_id": "exp_123",
                    "experiment_run_id": "run_123",
                    "project_id": "project_alpha",
                },
                "tenant_id": "tenant_acme",
            }
        )
        result = await self.ops._parse_session_response(mock_response)
        session_id, exp_id, run_id = result
        assert session_id == "session_123"
        assert exp_id == "exp_123"
        assert run_id == "run_123"
        assert result.project_id == "project_alpha"
        assert result.tenant_id == "tenant_acme"

    @pytest.mark.asyncio
    async def test_parse_response_with_missing_ids_stays_none(self):
        """Missing experiment IDs stay None -- never substituted with session_id."""
        mock_response = AsyncMock()
        mock_response.json = AsyncMock(
            return_value={
                "session_id": "session_456",
                "metadata": {},
            }
        )
        session_id, exp_id, run_id = await self.ops._parse_session_response(
            mock_response
        )
        assert session_id == "session_456"
        assert exp_id is None
        assert run_id is None


# TraigentBackend #3735 / TraigentSchema #536 (session_create_response_schema.json):
# the documented POST /api/v1/sessions shapes, hard-coded.
_REAL_META = {
    "experiment_id": "e-1",
    "experiment_run_id": "r-1",
    "total_configurations": 4,
    "agent_id": None,
}
REAL_SCOPED_RESPONSE = {
    "session_id": "s-1",
    "status": "created",
    "metadata": dict(_REAL_META),
    "project_id": "p-1",
    "tenant_id": "t-1",
}
REAL_LEGACY_SCOPED_RESPONSE = {
    "success": True,
    "message": "ok",
    "session_id": "s-1",
    "metadata": dict(_REAL_META),
    "data": {"session_id": "s-1", "metadata": dict(_REAL_META)},
    "project_id": "p-1",
    "tenant_id": "t-1",
}
REAL_SCOPELESS_RESPONSE = {
    "session_id": "s-1",
    "status": "created",
    "metadata": dict(_REAL_META),
}


class TestParseSessionResponseRealBackendShape:
    """Pin ``_parse_session_response`` against the real backend response."""

    @staticmethod
    async def _parse(payload):
        response = AsyncMock()
        response.json = AsyncMock(return_value=payload)
        return await ApiOperations(Mock())._parse_session_response(response)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload", [REAL_SCOPED_RESPONSE, REAL_LEGACY_SCOPED_RESPONSE]
    )
    async def test_top_level_scope_is_read(self, payload):
        """Contract backend #3735 / schema #536: top-level project_id/tenant_id
        (typed and legacy envelopes) land on the parsed result."""
        result = await self._parse(payload)
        assert tuple(result)[:3] == ("s-1", "e-1", "r-1")
        assert result.project_id == "p-1"
        assert result.tenant_id == "t-1"

    @pytest.mark.asyncio
    async def test_scopeless_response_leaves_scope_none(self):
        """Contract backend #3735 / schema #536: omitted keys -> None."""
        result = await self._parse(REAL_SCOPELESS_RESPONSE)
        assert result.project_id is None
        assert result.tenant_id is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("empty", ["", None, "  "])
    async def test_empty_or_null_scope_is_none(self, empty):
        """Contract backend #3735 / schema #536: empty/null ids normalize to
        None so they can never reach the portal URL."""
        result = await self._parse(
            dict(REAL_SCOPED_RESPONSE, project_id=empty, tenant_id=empty)
        )
        assert result.project_id is None
        assert result.tenant_id is None


class TestUpdateConfigRunStatusSuccess:
    """Test update_config_run_status with successful responses."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        mock_client.project_id = "proj_1"
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_successful_status_update_200(self):
        """Test successful status update returns True."""
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.text = AsyncMock(return_value="OK")

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_status("config_123", "COMPLETED")
            assert result is True

    @pytest.mark.asyncio
    async def test_successful_status_update_204(self):
        """Test successful status update with 204 returns True."""
        mock_response = AsyncMock()
        mock_response.status = 204

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_status("config_123", "COMPLETED")
            assert result is True

    @pytest.mark.asyncio
    async def test_failed_status_update_returns_false(self):
        """Test failed status update returns False."""
        mock_response = AsyncMock()
        mock_response.status = 400
        mock_response.text = AsyncMock(return_value="Bad Request")

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_status("config_123", "COMPLETED")
            assert result is False

    @pytest.mark.asyncio
    async def test_exception_returns_false(self):
        """Test exception during update returns False."""
        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                side_effect=Exception("Connection failed")
            )

            result = await self.ops.update_config_run_status("config_123", "COMPLETED")
            assert result is False

    @pytest.mark.asyncio
    async def test_failure_status_sends_error_message_on_wire(self):
        """Traigent#1885 (companion to TraigentBackend#2002): a failed config
        run's failure reason must actually be sent, using the canonical
        ``error_message`` key the backend reads (not the legacy ``error``
        alias, which only exists for old senders)."""
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.text = AsyncMock(return_value="OK")

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_status(
                "config_123", "FAILED", error_message="evaluator raised ValueError"
            )
            assert result is True

        _, kwargs = mock_session.put.call_args
        assert kwargs["json"]["error_message"] == "trial_failed"  # closed code (#2241)
        assert "error" not in kwargs["json"]

    @pytest.mark.asyncio
    async def test_success_status_sends_no_error_message(self):
        """The happy path must stay byte-identical: no error_message key at all
        when none was supplied."""
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.text = AsyncMock(return_value="OK")

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_status("config_123", "COMPLETED")
            assert result is True

        _, kwargs = mock_session.put.call_args
        assert "error_message" not in kwargs["json"]

    @pytest.mark.asyncio
    async def test_error_message_is_length_capped_below_backend_limit(self):
        """The backend caps error_message at MAX_TRIAL_ERROR_MESSAGE_LENGTH
        (2000 chars per TraigentBackend PR #2002). The SDK must never send a
        message longer than that; it reuses the same sanitize_error_message()
        truncation (to 1000 chars) already applied on the session-results
        path, which is stricter than the backend's cap."""
        mock_response = AsyncMock()
        mock_response.status = 200
        mock_response.text = AsyncMock(return_value="OK")

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        oversized_message = "x" * 5000
        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_status(
                "config_123", "FAILED", error_message=oversized_message
            )
            assert result is True

        _, kwargs = mock_session.put.call_args
        sent_error_message = kwargs["json"]["error_message"]
        assert len(sent_error_message) <= 2000  # backend MAX_TRIAL_ERROR_MESSAGE_LENGTH


class TestUpdateConfigRunMeasuresSuccess:
    """Test update_config_run_measures with various metric mappings."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        mock_client.project_id = "proj_1"
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_successful_measures_update(self):
        """Test successful measures update returns True."""
        mock_response = AsyncMock()
        mock_response.status = 200

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_measures(
                "config_123", {"accuracy": 0.95, "score": 0.9}
            )
            assert result is True

    @pytest.mark.asyncio
    async def test_measures_update_with_execution_time(self):
        """Test measures update with execution time."""
        mock_response = AsyncMock()
        mock_response.status = 200

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_measures(
                "config_123", {"accuracy": 0.95}, execution_time=1.5
            )
            assert result is True

    @pytest.mark.asyncio
    async def test_measures_update_with_all_standard_metrics(self):
        """Test measures update with all standard Traigent metrics."""
        mock_response = AsyncMock()
        mock_response.status = 200

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_measures(
                "config_123",
                {
                    "accuracy": 0.95,
                    "faithfulness": 0.9,
                    "relevance": 0.85,
                    "latency": 100.0,
                    "cost": 0.01,
                    "context_precision": 0.88,
                    "context_recall": 0.92,
                    "custom_metric": 0.75,
                },
            )
            assert result is True

    @pytest.mark.asyncio
    async def test_measures_update_uses_accuracy_as_score_fallback(self):
        """Test measures update uses accuracy as score when no explicit score."""
        mock_response = AsyncMock()
        mock_response.status = 200

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            # Only accuracy, no score - should use accuracy as score
            result = await self.ops.update_config_run_measures(
                "config_123", {"accuracy": 0.95}
            )
            assert result is True

    @pytest.mark.asyncio
    async def test_measures_update_handles_none_values(self):
        """Test measures update handles None values gracefully."""
        mock_response = AsyncMock()
        mock_response.status = 200

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_measures(
                "config_123", {"accuracy": 0.95, "score": None, "latency": None}
            )
            assert result is True

    @pytest.mark.asyncio
    async def test_measures_update_handles_invalid_values(self):
        """Test measures update rejects invalid non-numeric values.

        The implementation correctly rejects metrics with non-numeric values
        (like strings) rather than silently converting them. This ensures
        data integrity - users are notified of invalid metrics in their code.
        """
        # No mock needed - validation happens before HTTP call
        # Test with non-numeric value - should be rejected
        result = await self.ops.update_config_run_measures(
            "config_123", {"accuracy": 0.95, "custom": "invalid"}
        )
        # Invalid metrics are rejected (returns False) - this is correct behavior
        # Silently converting "invalid" to 0.0 would mask bugs in user code
        assert result is False

    @pytest.mark.asyncio
    async def test_measures_update_failure_returns_false(self):
        """Test measures update failure returns False."""
        mock_response = AsyncMock()
        mock_response.status = 500
        mock_response.text = AsyncMock(return_value="Internal Server Error")

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            result = await self.ops.update_config_run_measures(
                "config_123", {"accuracy": 0.95}
            )
            assert result is False

    @pytest.mark.asyncio
    async def test_measures_update_exception_returns_false(self):
        """Test measures update exception returns False."""
        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(side_effect=Exception("Network error"))

            result = await self.ops.update_config_run_measures(
                "config_123", {"accuracy": 0.95}
            )
            assert result is False


class TestUpdateExperimentRunStatusSuccess:
    """Test update_experiment_run_status_on_completion with various scenarios."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = "https://api.example.com"
        self.ops = ApiOperations(mock_client)

    @pytest.mark.asyncio
    async def test_successful_status_update(self):
        """Test successful experiment run status update."""
        mock_response = AsyncMock()
        mock_response.status = 200

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            # Should not raise
            await self.ops.update_experiment_run_status_on_completion(
                "run_123", "completed"
            )

    @pytest.mark.asyncio
    async def test_status_update_with_204(self):
        """Test status update with 204 response."""
        mock_response = AsyncMock()
        mock_response.status = 204

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            await self.ops.update_experiment_run_status_on_completion(
                "run_123", "failed"
            )

    @pytest.mark.asyncio
    async def test_invalid_status_uses_unknown_default(self):
        """Invalid status -> neutral UNKNOWN, NOT FAILED (issue #1302, AC3).

        Pre-#1302 the gate defaulted unexpected statuses to FAILED — asserting
        failure on a status we did not understand. The corrected behavior sends
        the neutral UNKNOWN member (valid on both backend run enums).
        """
        mock_response = AsyncMock()
        mock_response.status = 200

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            await self.ops.update_experiment_run_status_on_completion(
                "run_123", "unknown_status"
            )
            sent_status = mock_session.put.call_args.kwargs["json"]["status"]
            assert sent_status == "UNKNOWN"
            assert sent_status != "FAILED"

    @pytest.mark.asyncio
    async def test_running_status_persists_as_running_not_active(self):
        """In-flight 'running' must persist as RUNNING, not session ACTIVE.

        Core #1302 regression witness on the experiment-run PUT body: before the
        fix this sent ACTIVE which the backend 400-rejects, so an SDK run could
        never persist its in-flight state.
        """
        mock_response = AsyncMock()
        mock_response.status = 200

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            await self.ops.update_experiment_run_status_on_completion(
                "run_123", "running"
            )
            sent_status = mock_session.put.call_args.kwargs["json"]["status"]
            assert sent_status == "RUNNING"
            assert sent_status not in {"ACTIVE", "CREATED"}

    @pytest.mark.asyncio
    async def test_failed_update_logs_warning(self):
        """Test failed update logs warning."""
        mock_response = AsyncMock()
        mock_response.status = 500
        mock_response.text = AsyncMock(return_value="Internal Server Error")

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            # Should not raise, just log warning
            await self.ops.update_experiment_run_status_on_completion(
                "run_123", "completed"
            )

    @pytest.mark.asyncio
    async def test_exception_logs_warning(self):
        """Test exception logs warning."""
        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(side_effect=Exception("Network error"))

            # Should not raise, just log warning
            await self.ops.update_experiment_run_status_on_completion(
                "run_123", "completed"
            )

    @pytest.mark.asyncio
    async def test_pruned_status_accepted(self):
        """Test pruned status is accepted."""
        mock_response = AsyncMock()
        mock_response.status = 200

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            await self.ops.update_experiment_run_status_on_completion(
                "run_123", "pruned"
            )

    @pytest.mark.asyncio
    async def test_cancelled_status_accepted(self):
        """Test cancelled status is accepted."""
        mock_response = AsyncMock()
        mock_response.status = 200

        mock_session = AsyncMock()
        mock_session.put = Mock(
            return_value=AsyncMock(
                __aenter__=AsyncMock(return_value=mock_response), __aexit__=AsyncMock()
            )
        )

        with patch("traigent.cloud.api_operations.aiohttp") as mock_aiohttp:
            mock_aiohttp.ClientSession = Mock(
                return_value=AsyncMock(
                    __aenter__=AsyncMock(return_value=mock_session),
                    __aexit__=AsyncMock(),
                )
            )
            mock_aiohttp.ClientTimeout = Mock()

            await self.ops.update_experiment_run_status_on_completion(
                "run_123", "cancelled"
            )


class TestTypedConfigurationSpace:
    """Tests for _typed_configuration_space normalization."""

    def test_list_becomes_categorical(self):
        result = _typed_configuration_space({"model": ["gpt-4o-mini", "gpt-4o"]})
        assert result == {
            "model": {"type": "categorical", "choices": ["gpt-4o-mini", "gpt-4o"]}
        }

    def test_numeric_tuple_becomes_a_range(self):
        result = _typed_configuration_space({"depth": (1, 8)})
        assert result == {"depth": {"type": "int", "low": 1, "high": 8}}

    def test_scalar_float_becomes_single_choice_categorical(self):
        # temperature=0.0 (fixed value) must be wrapped, not passed raw to BE
        result = _typed_configuration_space({"temperature": 0.0})
        assert result == {"temperature": {"type": "categorical", "choices": [0.0]}}

    def test_scalar_int_becomes_single_choice_categorical(self):
        result = _typed_configuration_space({"top_k": 5})
        assert result == {"top_k": {"type": "categorical", "choices": [5]}}

    def test_scalar_str_becomes_single_choice_categorical(self):
        result = _typed_configuration_space({"model": "gpt-4o"})
        assert result == {"model": {"type": "categorical", "choices": ["gpt-4o"]}}

    def test_dict_with_low_high_floats_infers_float_type(self):
        result = _typed_configuration_space({"temperature": {"low": 0.0, "high": 1.0}})
        assert result == {"temperature": {"type": "float", "low": 0.0, "high": 1.0}}

    def test_dict_with_low_high_ints_and_no_type_is_a_float_range(self):
        # The samplers draw floats from a range dict unless its type says int.
        result = _typed_configuration_space({"top_k": {"low": 1, "high": 10}})
        assert result == {"top_k": {"type": "float", "low": 1, "high": 10}}

    def test_dict_with_type_already_set_passes_through(self):
        entry = {"type": "float", "low": 0.0, "high": 1.0}
        result = _typed_configuration_space({"temperature": entry})
        assert result["temperature"] is entry

    def test_mixed_space_normalizes_all_entries(self):
        # Realistic user space: model categorical list, temperature scalar fixed value
        result = _typed_configuration_space(
            {
                "model": ["gpt-4o-mini", "gpt-4o"],
                "temperature": 0.0,
            }
        )
        assert result == {
            "model": {"type": "categorical", "choices": ["gpt-4o-mini", "gpt-4o"]},
            "temperature": {"type": "categorical", "choices": [0.0]},
        }

    def test_non_dict_space_passes_through(self):
        assert _typed_configuration_space(None) is None
        assert _typed_configuration_space("bad") == "bad"

    def test_bool_scalar_wrapped_not_confused_with_int(self):
        # bool is a subclass of int; verify it still gets wrapped as categorical
        result = _typed_configuration_space({"flag": True})
        assert result == {"flag": {"type": "categorical", "choices": [True]}}

    def test_dict_with_only_high_infers_float(self):
        # partial range dict — type can't be int if one bound is missing/float
        result = _typed_configuration_space({"x": {"high": 1.5}})
        assert result["x"]["type"] == "float"


class TestOrchestratorObjectivesPayload:
    """Pin the fix site for Traigent#1715: the orchestrator must emit weighted
    objective dicts when an ObjectiveSchema is declared (a passthrough-only
    builder test would pass even if the orchestrator reverted to bare names)."""

    def _orchestrator_with(self, schema, optimizer_objectives):
        from unittest.mock import MagicMock

        from traigent.core.orchestrator import OptimizationOrchestrator

        orch = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
        orch.objective_schema = schema
        orch.optimizer = MagicMock()
        orch.optimizer.objectives = optimizer_objectives
        return orch

    def test_schema_weights_emitted_as_dicts(self):
        from traigent.core.objectives import ObjectiveDefinition, ObjectiveSchema

        schema = ObjectiveSchema.from_objectives(
            [
                ObjectiveDefinition(
                    name="accuracy", orientation="maximize", weight=0.7
                ),
                ObjectiveDefinition(name="cost", orientation="minimize", weight=0.2),
                ObjectiveDefinition(name="latency", orientation="minimize", weight=0.1),
            ]
        )
        orch = self._orchestrator_with(schema, ["accuracy", "cost", "latency"])
        payload = orch._build_session_objectives_payload()
        assert payload == [
            {"name": "accuracy", "orientation": "maximize", "weight": 0.7},
            {"name": "cost", "orientation": "minimize", "weight": 0.2},
            {"name": "latency", "orientation": "minimize", "weight": 0.1},
        ]

    def test_no_schema_falls_back_to_bare_names(self):
        orch = self._orchestrator_with(None, ["accuracy", "cost"])
        assert orch._build_session_objectives_payload() == ["accuracy", "cost"]


class TestOrchestratorDefaultConfigPayload:
    """Pin the fix site for Traigent#1723 (g1:F2): @optimize(default_config=...)
    is materialized locally (_init_default_config) but was never placed on the
    session-create wire. A builder-only test would pass even if the
    orchestrator never called the new payload method, so this pins
    _build_session_default_config_payload directly."""

    def _orchestrator_with(self, default_config):
        from traigent.core.orchestrator import OptimizationOrchestrator

        orch = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
        orch._default_config = default_config
        orch._seed_configs = []
        return orch

    def test_declared_default_config_is_projected(self):
        orch = self._orchestrator_with({"model": "fast", "temperature": 0.2})
        payload = orch._build_session_default_config_payload()
        assert payload == {"model": "fast", "temperature": 0.2}

    def test_declared_default_config_is_a_copy_not_the_live_object(self):
        """The wire payload must not alias the orchestrator's live state."""
        live = {"model": "fast"}
        orch = self._orchestrator_with(live)
        payload = orch._build_session_default_config_payload()
        payload["model"] = "mutated"
        assert live["model"] == "fast"

    def test_no_default_config_returns_none(self):
        orch = self._orchestrator_with(None)
        assert orch._build_session_default_config_payload() is None

    def test_empty_default_config_returns_none(self):
        orch = self._orchestrator_with({})
        assert orch._build_session_default_config_payload() is None

    def test_peeking_does_not_consume_the_baseline_trial_seed(self):
        """Projecting onto the wire must not interfere with the SEPARATE
        local consumption path that seeds the actual baseline trial
        (_consume_default_config) — it must still fire exactly once."""
        from unittest.mock import MagicMock

        orch = self._orchestrator_with({"model": "fast"})
        orch._default_config_used = False
        orch.optimizer = MagicMock(spec=[])

        # Peek for the wire payload (as the session-create call site does).
        wire_payload = orch._build_session_default_config_payload()
        assert wire_payload == {"model": "fast"}

        # The baseline-trial consumer must still see it as available.
        consumed = orch._consume_default_config()
        assert consumed == {"model": "fast"}
        # And consumption remains one-shot.
        assert orch._consume_default_config() is None


_CONTENT_LESS_URL = "https://api.example.test"
_AGENT_REF = "agentref_" + "a" * 32
_KEY_A = "tg_" + "a" * 61
_KEY_B = "tg_" + "b" * 61


def _ops_for(auth: AuthManager) -> ApiOperations:
    client = Mock()
    client.backend_config.api_base_url = _CONTENT_LESS_URL
    client.auth_manager = Mock(spec=["auth"])
    client.auth_manager.auth = auth
    return ApiOperations(client)


async def _accept_key(self, api_key):  # noqa: ARG001 - backend validation boundary
    return None


def _backend_accepts_keys():
    """Patch the backend validation call only; every other auth step is real."""
    return patch.object(AuthManager, "_validate_api_key_with_backend", new=_accept_key)


def _spy_cache_reads_and_writes(monkeypatch):
    reads, writes = [], []
    orig_load = content_less_session.RefCache._load
    orig_save = content_less_session.RefCache._save
    monkeypatch.setattr(
        content_less_session.RefCache,
        "_load",
        lambda self: reads.append(1) or orig_load(self),
    )
    monkeypatch.setattr(
        content_less_session.RefCache,
        "_save",
        lambda self, data: writes.append(1) or orig_save(self, data),
    )
    return reads, writes


class TestContentLessPrincipal:
    """The cache scope is derived from the headers the request is sent with.

    Each test builds the real outgoing headers with ``AuthManager.get_auth_headers``
    and checks both the cache selection and the credential on the wire.
    """

    @pytest.mark.asyncio
    async def test_single_key_scope_is_the_fingerprint_of_the_outgoing_key(self):
        auth = AuthManager(api_key=_KEY_A)
        with _backend_accepts_keys():
            assert (await auth.authenticate()).success
            headers = await auth.get_auth_headers()
        assert headers["X-API-Key"] == _KEY_A
        principal = _ops_for(auth)._principal_for_headers(headers)
        assert principal == content_less_session.RefCache.principal(
            _CONTENT_LESS_URL, content_less_session.credential_fingerprint(_KEY_A)
        )

    @pytest.mark.asyncio
    async def test_same_preview_different_keys_do_not_share_refs(self, tmp_path):
        key_1 = "tg_a" + "1" * 56 + "wxyz"
        key_2 = "tg_a" + "2" * 56 + "wxyz"
        assert APIKeyManager.mask_key(key_1) == APIKeyManager.mask_key(key_2)
        principals = []
        for key in (key_1, key_2):
            auth = AuthManager(api_key=key)
            with _backend_accepts_keys():
                assert (await auth.authenticate()).success
                headers = await auth.get_auth_headers()
            principals.append(_ops_for(auth)._principal_for_headers(headers))
        principal_1, principal_2 = principals
        assert principal_1 is not None and principal_2 is not None
        assert principal_1 != principal_2

        cache = content_less_session.RefCache(tmp_path / "refs.json")
        local_keys = {"agent": "agent-x"}
        cache.store(principal_1, "t1", "p1", local_keys, {"agent": _AGENT_REF})
        assert cache.lookup(principal_1, local_keys) == {"agent": _AGENT_REF}
        assert cache.lookup(principal_2, local_keys) == {}

    @pytest.mark.asyncio
    async def test_reauthenticated_key_is_the_scope_not_the_earlier_one(
        self, tmp_path, monkeypatch
    ):
        """A is authenticated and cached; A is dropped; B is in env and is re-authenticated.

        Clearing A is the reproducible form of the divergence: the earlier key stays
        in ``_last_auth_result`` and A's refs stay in the cache. The request must carry
        B, and the scope must be B's, with A's refs not used.
        """
        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
        local_keys = {"agent": "agent-x"}
        cache = content_less_session.RefCache(tmp_path / "refs.json")
        auth = AuthManager(api_key=_KEY_A)
        with _backend_accepts_keys():
            assert (await auth.authenticate()).success
            headers_a = await auth.get_auth_headers()
        ops = _ops_for(auth)
        principal_a = ops._principal_for_headers(headers_a)
        cache.store(principal_a, "t1", "p1", local_keys, {"agent": _AGENT_REF})
        assert cache.lookup(principal_a, local_keys) == {"agent": _AGENT_REF}

        auth.set_api_key(None)
        monkeypatch.setenv("TRAIGENT_API_KEY", _KEY_B)
        with _backend_accepts_keys():
            headers_b = await auth.get_auth_headers()
        assert headers_b["X-API-Key"] == _KEY_B
        principal_b = ops._principal_for_headers(headers_b)
        assert principal_b == content_less_session.RefCache.principal(
            _CONTENT_LESS_URL, content_less_session.credential_fingerprint(_KEY_B)
        )
        assert principal_b != principal_a
        assert cache.lookup(principal_b, local_keys) == {}

    @pytest.mark.asyncio
    async def test_api_key_then_jwt_is_never_cached(self, monkeypatch, tmp_path):
        """A JWT request carries no X-API-Key: no cache read, no cache write."""
        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
        local_keys = {"agent": "agent-x"}
        cache = content_less_session.RefCache(tmp_path / "refs.json")
        auth = AuthManager(api_key=_KEY_A)
        with _backend_accepts_keys():
            assert (await auth.authenticate()).success
        ops = _ops_for(auth)
        principal_a = ops._principal_for_headers(await auth.get_auth_headers())
        cache.store(principal_a, "t1", "p1", local_keys, {"agent": _AGENT_REF})

        validator_result = type(
            "ValidationResult",
            (),
            {
                "valid": True,
                "claims": {"sub": "test"},
                "warnings": [],
                "expires_at": None,
                "error": None,
            },
        )()
        with patch(
            "traigent.security.jwt_validator.get_secure_jwt_validator"
        ) as validator:
            validator.return_value.validate_token.return_value = validator_result
            jwt_result = await auth.authenticate(
                AuthCredentials(
                    mode=AuthMode.JWT_TOKEN,
                    jwt_token="header.payload.signature",
                )
            )
        assert jwt_result.success
        headers = await auth.get_auth_headers()
        assert "X-API-Key" not in headers
        assert headers["Authorization"].startswith("Bearer ")

        principal = ops._principal_for_headers(headers)
        assert principal is None
        reads, writes = _spy_cache_reads_and_writes(monkeypatch)
        assert cache.lookup(principal, local_keys) == {}
        cache.store(principal, "t1", "p1", local_keys, {"agent": _AGENT_REF})
        assert reads == []
        assert writes == []

    @pytest.mark.asyncio
    async def test_cleared_key_with_no_other_source_sends_nothing_cacheable(
        self, monkeypatch
    ):
        monkeypatch.delenv("TRAIGENT_API_KEY", raising=False)
        auth = AuthManager(api_key=_KEY_A)
        with _backend_accepts_keys():
            assert (await auth.authenticate()).success
        auth.set_api_key(None)
        with _backend_accepts_keys(), pytest.raises(Exception):  # noqa: B017
            await auth.get_auth_headers()
        assert _ops_for(auth)._principal_for_headers({}) is None

    def test_unknown_identity_skips_cache_read_and_write(self, tmp_path, monkeypatch):
        cache_path = tmp_path / "refs.json"
        local_keys = {"agent": "agent-x"}
        legacy = content_less_session._digest(f"{_CONTENT_LESS_URL}\x00")
        seeded = content_less_session.RefCache(cache_path)
        seeded.store(legacy, "t1", "p1", local_keys, {"agent": _AGENT_REF})
        # Control: a known scope reads the populated entry from this same file.
        assert seeded.lookup(legacy, local_keys) == {"agent": _AGENT_REF}

        reads, writes = _spy_cache_reads_and_writes(monkeypatch)
        cache = content_less_session.RefCache(cache_path)
        assert cache.lookup(None, local_keys) == {}
        cache.store(None, "t1", "p1", local_keys, {"agent": _AGENT_REF})
        assert reads == []
        assert writes == []

    def test_fingerprint_is_domain_separated_stable_and_hides_the_key(self):
        headers = {"X-API-Key": _KEY_A}
        principal = content_less_session.principal_for_headers(
            _CONTENT_LESS_URL, headers
        )
        assert principal == content_less_session.principal_for_headers(
            _CONTENT_LESS_URL, dict(headers)
        )
        fingerprint = hashlib.pbkdf2_hmac(
            "sha256", _KEY_A.encode(), b"traigent-content-less-principal-v1", 200_000
        ).hex()
        assert principal == content_less_session.RefCache.principal(
            _CONTENT_LESS_URL, fingerprint
        )
        assert fingerprint == content_less_session.credential_fingerprint(_KEY_A)
        assert _KEY_A not in principal and "a" * 61 not in principal

    def test_ambiguous_or_mixed_headers_are_never_cacheable(self):
        url = _CONTENT_LESS_URL
        assert content_less_session.principal_for_headers(url, {}) is None
        assert (
            content_less_session.principal_for_headers(
                url, {"X-API-Key": _KEY_A, "Authorization": "Bearer t"}
            )
            is None
        )
        assert (
            content_less_session.principal_for_headers(
                url, {"X-API-Key": _KEY_A, "x-api-key": _KEY_B}
            )
            is None
        )
        assert (
            content_less_session.principal_for_headers(url, {"X-API-Key": ""}) is None
        )
        assert (
            content_less_session.principal_for_headers(None, {"X-API-Key": _KEY_A})
            is None
        )


class TestStrictModeMissingEndpointFailsClosed:
    """Strict self-hosted mode: run-status/measures updates raise, not return False."""

    def setup_method(self):
        from traigent.config.backend_config import EndpointNotConfiguredError

        self._exc = EndpointNotConfiguredError
        mock_client = Mock()
        mock_client.auth_manager = Mock()
        mock_client.auth_manager.augment_headers = AsyncMock(
            return_value={"Content-Type": _JSON_CONTENT_TYPE}
        )
        mock_client.backend_config = Mock()
        mock_client.backend_config.api_base_url = None
        self.ops = ApiOperations(mock_client)

    def _patches(self):
        exc = self._exc

        def _no_endpoint():
            raise exc("no endpoint configured")

        session_cm = AsyncMock(
            __aenter__=AsyncMock(return_value=AsyncMock()), __aexit__=AsyncMock()
        )
        return (
            patch("traigent.cloud.api_operations.aiohttp"),
            patch(
                "traigent.cloud.api_operations.gate_session",
                Mock(return_value=session_cm),
            ),
            patch(
                "traigent.cloud.api_operations.BackendConfig.get_backend_api_url",
                staticmethod(_no_endpoint),
            ),
        )

    @pytest.mark.asyncio
    async def test_update_config_run_status_raises(self):
        p1, p2, p3 = self._patches()
        with p1, p2, p3:
            with pytest.raises(self._exc):
                await self.ops.update_config_run_status("config_123", "COMPLETED")

    @pytest.mark.asyncio
    async def test_update_config_run_measures_raises(self):
        p1, p2, p3 = self._patches()
        with p1, p2, p3:
            with pytest.raises(self._exc):
                await self.ops.update_config_run_measures(
                    "config_123", {"accuracy": 0.9}
                )


class TestLegacyRetryEligibility:
    """#2818: the typed-to-legacy retry is only for failures about the typed shape."""

    @staticmethod
    def _run(monkeypatch, status, body):
        from traigent.cloud.client import CloudServiceError
        from traigent.cloud.session_types import SessionCreationFailureDetail

        monkeypatch.setenv("TRAIGENT_SESSION_CONTRACT", "auto")
        client = Mock()
        client.auth_manager.augment_headers = AsyncMock(return_value={})
        ops = ApiOperations(client)
        request = SessionCreationRequest(
            function_name="test_func",
            configuration_space={"param": [1, 2, 3]},
            objectives=["maximize"],
            max_trials=10,
        )
        exc = CloudServiceError(f"Session creation failed: HTTP {status}")
        exc.session_creation_failure = SessionCreationFailureDetail.from_http_response(
            status, body
        )
        post = AsyncMock(side_effect=[exc, ("sid", "exp", "run")])
        return ops, request, exc, post

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "body"),
        [
            (413, '{"error_code": "PAYLOAD_TOO_LARGE"}'),
            (429, '{"error_code": "rate_limited"}'),
            (500, '{"error_code": "internal_error"}'),
            (503, '{"error_code": "service_unavailable"}'),
        ],
    )
    async def test_non_shape_failures_post_exactly_once(
        self, monkeypatch, status, body
    ):
        from traigent.cloud.client import CloudServiceError

        ops, request, exc, post = self._run(monkeypatch, status, body)
        with (
            patch(
                "traigent.cloud.api_operations.is_backend_offline", return_value=False
            ),
            patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", True),
            patch.object(ops, "_post_session_creation", new=post),
            patch.object(ops, "_is_governed_request", return_value=False),
        ):
            with pytest.raises(CloudServiceError):
                await ops.create_traigent_session_via_api(request)
        assert post.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [400, 404, 405, 415, 422, 426])
    async def test_typed_shape_failures_still_retry_once(self, monkeypatch, status):
        ops, request, exc, post = self._run(
            monkeypatch, status, '{"error_code": "validation_error"}'
        )
        with (
            patch(
                "traigent.cloud.api_operations.is_backend_offline", return_value=False
            ),
            patch("traigent.cloud.api_operations.AIOHTTP_AVAILABLE", True),
            patch.object(ops, "_post_session_creation", new=post),
            patch.object(ops, "_is_governed_request", return_value=False),
            patch.object(ops, "_build_legacy_session_payload", return_value={}),
        ):
            result = await ops.create_traigent_session_via_api(request)
        assert post.await_count == 2
        assert result == ("sid", "exp", "run")
