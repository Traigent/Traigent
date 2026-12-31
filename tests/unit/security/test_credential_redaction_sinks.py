"""Credential redaction at repr, log and diagnostic sinks.

One shared primitive (``traigent.security.redaction``) backs every sink:
dataclass/model ``repr``, the INFO trial-config log, persisted optimization
logs, free-text error redaction and the public global-config view.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import pathlib

import pytest

from traigent.cloud.auth import APIKey, AuthResult, AuthStatus
from traigent.core.evaluator_wrapper import _redact_config_for_log
from traigent.security.redaction import (
    is_secret_key_name,
    redact_credential_text,
    redact_mapping_for_log,
    redact_sensitive_text,
)
from traigent.utils.optimization_logger import sanitize_for_logging

# Synthetic canaries; none is a real credential.
CANARY = "Zq9canaryValue0123456789xyz"  # pragma: allowlist secret
KEY_CANARY = "tg_CANARY0123456789abcdefSECRETVALUE9999"  # pragma: allowlist secret

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
PACKAGE_ROOT = REPO_ROOT / "traigent"


# ---------------------------------------------------------------- predicate


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "apiKey",
        "api-key",
        "x-api-key",
        "X-API-KEY",
        "Authorization",
        "proxy-authorization",
        "bearer",
        "accessToken",
        "access_token",
        "refresh-token",
        "secretKey",
        "client_secret",
        "password",
        "passwd",
        "passphrase",
        "Set-Cookie",
        "credentials",
        "jwt",
        "jwt_token",
        "private.key",
        "authToken",
        "tokenSecret",
        "token_secret",
        "tokens",
        "api_tokens",
        "access_tokens",
        "tokenString",
        "max_tokens_secret",
    ],
)
def test_secret_key_variants_are_flagged(key: str) -> None:
    assert is_secret_key_name(key)


@pytest.mark.parametrize(
    "key",
    [
        "max_tokens",
        "maxTokens",
        "token_count",
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
        "cache_read_tokens",
        "first_token_ms",
        "total_input_tokens",
        "exclusive_input_tokens",
        "cache_creation_tokens_by_ttl",
        "tokens_used",
        "tokens_per_second",
        "tokenizer",
        "temperature",
        "model",
        "passenger",
        "bypass",
        "oauthClient",
        "author",
        "author_user_id",
    ],
)
def test_harmless_keys_are_not_flagged(key: str) -> None:
    assert not is_secret_key_name(key)


# ----------------------------------------------------------------- free text


@pytest.mark.parametrize(
    "text",
    [
        f"password={CANARY}",
        f"api_key={CANARY}",
        f"client_secret = {CANARY}",
        f"x-api-key: {CANARY}",
        f"Authorization: Basic {CANARY}",
        f"connect failed for postgresql://svc:{CANARY}@db.internal:5432/app",
        f'{{"access_token": "{CANARY}"}}',
    ],
)
def test_text_redactor_masks_assignment_dsn_and_basic_forms(text: str) -> None:
    assert CANARY not in redact_sensitive_text(text)


def test_text_redactor_leaves_prose_and_counters_alone() -> None:
    text = "max_tokens=100 and token_count=5; invalid token: expired; user=bob"
    assert redact_sensitive_text(text) == text


@pytest.mark.parametrize(
    "text",
    [
        f"url: /v1/x?token={CANARY}",
        f"endpoint=https://h/?access_token={CANARY}",
        f"https://host/path?token={CANARY}&x=1",
        f"Max retries exceeded with url: /v1/e?api_key={CANARY} (Caused by X)",
        f"HTTPSConnectionPool: Max retries exceeded for url: https://h/p?x=1&password={CANARY}",
        f"--password {CANARY} --user bob",
        f'password="{CANARY} \\" tail" next',
    ],
)
def test_text_redactor_masks_query_string_and_cli_secrets(text: str) -> None:
    assert CANARY not in redact_credential_text(text)
    assert CANARY not in redact_sensitive_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "File x.py, line 3\n    token = self._get_token()\nKeyError",
        "password = getpass()",
        "Missing api_key: provide one",
        "retry url: https://h/p?x=1&page=2",
    ],
)
def test_text_redactor_leaves_code_and_prose_alone(text: str) -> None:
    assert redact_credential_text(text) == text


_MASKED = [
    "password: hunter",
    "secret: correcthorse",
    "api_key: secretvalue",
    "password:hunter2",
    "token: abcdefghij",
    "pw: hunter2",
    "apiKey: abc",
    "API_KEY:abcdef",
    "time: 12:30:45 refresh_token: x",
    "--api-key=abc123",
    "--api-key abc123",
    "password = hunter2",
    "password=abc(def",
    "password: a(b)c",
    "token=hunter2(x)",
    "password=get(1)xyz",
    "password: not hunter2",
    "password=<hunter2>",
    "api_key={{x}}real",
    "password: ${a}secret",
    "secret: required hunter2",
]
_UNTOUCHED = [
    "token = self._get_token()",
    "password = getpass()",
    "Missing api_key: provide one",
    "invalid password: expired",
    "api_key: <your key>",
    "password: ${DB_PASSWORD}",
    "token: None",
    "token: <redacted>",
    "password: {{vault_password}}",
    "Missing api_key: provide one",
]


@pytest.mark.parametrize("text", _MASKED)
def test_assignment_forms_fail_closed(text: str) -> None:
    value = text.replace("=", " ").replace(":", " ").split()[-1]
    out = redact_credential_text(text)
    assert value not in out, out
    assert "[REDACTED" in out
    # Every masked form ends in the mask: nothing of the value (not even the
    # part after a ``)`` or a glued placeholder) survives after the separator.
    assert out.endswith("[REDACTED]"), out


@pytest.mark.parametrize(
    ("text", "tail"),
    [
        ("password=Pa)sshunter2Zq9", "sshunter2Zq9"),
        ("password: [REDACTED]hunter2", "hunter2"),
        ("password=[REDACTED:api_key]hunter2", "hunter2"),
        ("token=${a}hunter2Zq9)x", "hunter2Zq9"),
        ("secret=a]b}c;rest", "b}c"),
        ('pw="abc"hunter2', "hunter2"),
        ("--password [REDACTED]hunter2", "hunter2"),
        ("https://x.test/?token=[REDACTED]hunter2&a=1", "hunter2"),
    ],
)
def test_mask_covers_the_whole_opaque_run(text: str, tail: str) -> None:
    out = redact_credential_text(text)
    assert tail not in out, out
    assert "[REDACTED" in out


@pytest.mark.parametrize(
    "text",
    [
        "password=[REDACTED]",
        "password: [REDACTED:api_key]",
        'password: "[REDACTED]"',
        "login(password=[REDACTED])",
        "?token=[REDACTED]&a=1",
        "--password [REDACTED]",
    ],
)
def test_already_redacted_values_are_left_alone(text: str) -> None:
    assert redact_credential_text(text) == text


@pytest.mark.parametrize("text", _UNTOUCHED)
def test_prose_and_placeholders_stay_readable(text: str) -> None:
    assert redact_credential_text(text) == text


# No clock assertions: each payload takes minutes with the quadratic regexes, so a
# generous timeout is a pure hang detector.
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "payload",
    [
        "a." * 400_000,
        "http://" * 100_000,
        "x=" * 200_000,
        "?a=" * 100_000,
        "token=" * 100_000,
    ],
)
def test_credential_text_pass_is_linear_on_long_input(payload: str) -> None:
    redact_credential_text(payload)


def test_sanitize_for_logging_plain_strings_get_the_text_pass() -> None:
    out = sanitize_for_logging(
        {
            "note": f"password={CANARY}",
            "dsn": f"postgresql://svc:{CANARY}@db/app",
            "msg": f"retry url: /v1?token={CANARY}",
        }
    )
    assert CANARY not in repr(out)


def test_generated_api_key_resource_key_is_hidden() -> None:
    from traigent.generated.schema_types import ApiKeyResourceSchema

    resource = ApiKeyResourceSchema(
        key=KEY_CANARY,
        key_id="id",
        key_prefix="tg_",
        key_name=None,
        key_type="user",
        created_at=None,
    )
    assert KEY_CANARY not in repr(resource)


# ------------------------------------------------------------- trial config


def test_trial_config_log_redacts_nested_and_header_credentials() -> None:
    config = {
        "model": "gpt-4o",
        "max_tokens": 256,
        "provider": {"api_key": CANARY, "timeout": 3},
        "headers": {"Authorization": f"Basic {CANARY}", "x-api-key": CANARY},
        "clients": [{"accessToken": CANARY}],
        "jwt": CANARY,
        "cookie": CANARY,
        "passphrase": CANARY,
    }
    redacted = _redact_config_for_log(config)
    assert CANARY not in repr(redacted)
    assert redacted["model"] == "gpt-4o"
    assert redacted["max_tokens"] == 256
    assert redacted["provider"]["timeout"] == 3
    # The input is never mutated.
    assert config["provider"]["api_key"] == CANARY


@pytest.mark.parametrize(
    "leaf",
    [
        f"postgresql://svc:{CANARY}@db.internal:5432/app",
        f"https://api.test/v1?api_key={CANARY}&x=1",
        f"connect failed, password={CANARY}",
        "sess_AK"
        + f"IAIOSFODNN7EXAMPLE then password={CANARY}",  # pragma: allowlist secret
    ],
)
def test_redact_mapping_for_log_string_leaves_get_the_text_pass(leaf: str) -> None:
    out = redact_mapping_for_log({"note": leaf, "nested": [{"url": leaf}]})
    assert CANARY not in repr(out)
    assert redact_mapping_for_log({"model": "gpt-4o"}) == {"model": "gpt-4o"}


def test_redact_mapping_for_log_handles_cycles() -> None:
    config: dict = {"model": "m"}
    config["self"] = config
    assert redact_mapping_for_log(config)["self"] == "<recursion>"


# ----------------------------------------------------- persisted logs sanitizer


@dataclasses.dataclass
class _Provider:
    api_key: str
    name: str = "openai"


def test_sanitize_for_logging_walks_dataclasses() -> None:
    out = sanitize_for_logging({"provider": _Provider(api_key=KEY_CANARY)})
    assert KEY_CANARY not in repr(out)
    assert out["provider"]["name"] == "openai"


def test_sanitize_for_logging_scrubs_exceptions_and_bytes() -> None:
    out = sanitize_for_logging(
        {
            "error": RuntimeError(f"401 for password={CANARY}"),
            "raw": f"Authorization: Bearer {CANARY}".encode(),
        }
    )
    assert CANARY not in repr(out)


def test_sanitize_for_logging_scrubs_non_string_keys() -> None:
    out = sanitize_for_logging({("k", f"api_key={CANARY}"): 1})
    assert CANARY not in repr(out)


@pytest.mark.parametrize(
    "key", ["accessToken", "secretKey", "passwd", "credentials", "cookie", "passphrase"]
)
def test_sanitize_for_logging_camel_case_and_extra_roots(key: str) -> None:
    out = sanitize_for_logging({key: "opaquevalue"})  # pragma: allowlist secret
    assert out[key] != "opaquevalue"


def test_sanitize_for_logging_masks_whole_subtree_under_credential_key() -> None:
    out = sanitize_for_logging({"credentials": {"user": "alice", "pw": "opaque"}})
    assert "alice" not in repr(out) and "opaque" not in repr(out)


def test_sanitize_for_logging_keeps_counters_and_plain_values() -> None:
    value = {"max_tokens": 10, "token_count": 3, "model": "gpt-4o"}
    assert sanitize_for_logging(value) == value


# ---------------------------------------------------------------------- repr


def test_api_key_and_auth_result_repr_hide_credentials() -> None:
    key = APIKey(key=KEY_CANARY, name="n", created_at=0)
    assert KEY_CANARY not in repr(key)
    assert KEY_CANARY not in f"{key!r}"
    result = AuthResult(
        success=True,
        status=AuthStatus.AUTHENTICATED,
        headers={"Authorization": f"Bearer {KEY_CANARY}", "X-API-Key": KEY_CANARY},
    )
    assert KEY_CANARY not in repr(result)
    assert KEY_CANARY not in str(result)
    # The data itself is untouched.
    assert result.headers["X-API-Key"] == KEY_CANARY


def test_nous_token_state_repr_hides_jwt() -> None:
    from traigent.integrations.llms.nous_auth import _TokenState

    state = _TokenState(jwt=KEY_CANARY, expires_at=1.0, refresh_binding="b")
    assert KEY_CANARY not in repr(state)


def _config_instances() -> list[object]:
    from traigent.admin.config import EnterpriseAdminConfig
    from traigent.cloud.benchmark_client import BenchmarkClientConfig
    from traigent.core_metrics.config import CoreMetricsConfig
    from traigent.evaluation.config import EvaluationConfig
    from traigent.observability.config import ObservabilityConfig
    from traigent.projects.config import ProjectManagementConfig
    from traigent.prompts.config import PromptManagementConfig

    kwargs = {
        "api_key": KEY_CANARY,
        "extra_headers": {"Authorization": f"Bearer {KEY_CANARY}"},
    }
    instances: list[object] = [
        cls(**kwargs)
        for cls in (
            EnterpriseAdminConfig,
            BenchmarkClientConfig.__mro__[0],
            CoreMetricsConfig,
            EvaluationConfig,
            ProjectManagementConfig,
            PromptManagementConfig,
        )
        if "extra_headers" in {f.name for f in dataclasses.fields(cls)}
    ]
    instances.append(BenchmarkClientConfig(api_key=KEY_CANARY))
    instances.append(
        ObservabilityConfig(backend_origin="", jwt_token=KEY_CANARY, **kwargs)
    )
    return instances


def test_client_config_reprs_hide_credentials() -> None:
    instances = _config_instances()
    assert len(instances) >= 7
    for config in instances:
        assert KEY_CANARY not in repr(config), type(config).__name__
        assert KEY_CANARY not in str(config), type(config).__name__


def test_hybrid_options_reprs_hide_auth_header() -> None:
    from traigent.api.decorators import HybridAPIOptions, LegacyOptimizeArgs
    from traigent.core.optimization_pipeline import HybridAPIEvaluatorOptions

    assert KEY_CANARY not in repr(HybridAPIOptions(auth_header=KEY_CANARY))
    assert KEY_CANARY not in repr(LegacyOptimizeArgs(hybrid_api_auth_header=KEY_CANARY))
    assert KEY_CANARY not in repr(HybridAPIEvaluatorOptions(auth_header=KEY_CANARY))


# Fields whose names match the credential roots but hold no secret.
_REPR_GUARD_ALLOWLIST = {
    ("traigent/cloud/auth.py", "AuthResult", "credentials"),  # masked AuthCredentials
    ("traigent/cloud/auth.py", "UnifiedAuthConfig", "token_refresh_threshold"),
    ("traigent/cloud/auth.py", "UnifiedAuthConfig", "cache_credentials"),
    ("traigent/cloud/auth.py", "UnifiedAuthConfig", "credentials_file"),
    ("traigent/cloud/auth.py", "UnifiedAuthConfig", "api_key_default_ttl_days"),
    ("traigent/cloud/auth.py", "UnifiedAuthConfig", "api_key_warning_days"),
    ("traigent/cloud/auth.py", "UnifiedAuthConfig", "api_key_critical_days"),
    ("traigent/security/config.py", "SecurityFlags", "allow_weak_credentials"),
    ("traigent/prompts/dtos.py", "PromptPlaygroundResult", "token_usage"),
    ("traigent/evaluators/metrics_tracker.py", "ExampleMetrics", "tokens"),
    ("traigent/evaluators/local.py", "_JudgeSpend", "tokens"),
}


def _credential_fields_with_default_repr() -> list[tuple[str, str, str]]:
    found: list[tuple[str, str, str]] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            decorators = " ".join(ast.unparse(d) for d in node.decorator_list)
            bases = " ".join(ast.unparse(b) for b in node.bases)
            if "dataclass" not in decorators and "BaseModel" not in bases:
                continue
            if any(
                isinstance(n, ast.FunctionDef) and n.name == "__repr__"
                for n in node.body
            ):
                continue
            for item in node.body:
                if not (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                ):
                    continue
                name = item.target.id
                if not is_secret_key_name(name) and name not in {"key", "jwt"}:
                    continue
                if name == "key" and node.name != "APIKey":
                    continue
                if "repr=False" in ast.unparse(item):
                    continue
                if (rel, node.name, name) in _REPR_GUARD_ALLOWLIST:
                    continue
                found.append((rel, node.name, name))
    return found


def test_no_credential_field_uses_the_default_repr() -> None:
    """Guard for the whole package: a new credential field must be repr=False."""
    assert _credential_fields_with_default_repr() == []


def test_generated_schema_records_hide_credential_fields() -> None:
    module = importlib.import_module("traigent.generated.schema_types")
    leaking = [
        f"{cls.__name__}.{f.name}"
        for cls in vars(module).values()
        if dataclasses.is_dataclass(cls)
        for f in dataclasses.fields(cls)
        if f.repr and is_secret_key_name(f.name)
    ]
    assert leaking == []


# ------------------------------------------------------- global config view


def test_configure_api_keys_never_reach_global_config_or_version_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import traigent

    # The test asserts on the whole mirror, so an ambient provider key (CI and
    # demo shells export ``OPENAI_API_KEY``) must not be able to leak into it.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from traigent.api import functions as fn

    saved = {
        k: dict(v) if isinstance(v, dict) else v for k, v in fn._GLOBAL_CONFIG.items()
    }
    try:
        with pytest.warns(UserWarning):
            traigent.configure(api_keys={"openai": f"sk-{CANARY}"})
        assert f"sk-{CANARY}" not in repr(fn.get_global_config())
        assert f"sk-{CANARY}" not in repr(fn.get_version_info())
        assert f"sk-{CANARY}" not in repr(fn._GLOBAL_CONFIG)
        # Even a value written straight into the mirror is masked on output.
        fn._GLOBAL_CONFIG["api_keys"]["anthropic"] = f"sk-{CANARY}"
        assert f"sk-{CANARY}" not in repr(fn.get_version_info())
        assert fn.get_api_key("openai") == f"sk-{CANARY}"
    finally:
        fn._GLOBAL_CONFIG.clear()
        fn._GLOBAL_CONFIG.update(saved)


def test_builder_global_config_views_mask_api_keys() -> None:
    """Reverting ``config_builder._public_view`` must turn this red."""
    from traigent.api import config_builder as cb
    from traigent.api import functions as fn

    saved = {
        k: dict(v) if isinstance(v, dict) else v for k, v in fn._GLOBAL_CONFIG.items()
    }
    try:
        fn._GLOBAL_CONFIG["api_keys"] = {"openai": f"sk-{CANARY}"}
        assert f"sk-{CANARY}" not in repr(cb.get_global_config())
        assert "openai" in cb.get_global_config()["api_keys"]
        builder = cb.ConfigurationBuilder.__new__(cb.ConfigurationBuilder)
        builder.global_config = fn._GLOBAL_CONFIG
        assert f"sk-{CANARY}" not in repr(builder.get_global_config())
    finally:
        fn._GLOBAL_CONFIG.clear()
        fn._GLOBAL_CONFIG.update(saved)


def test_non_mapping_api_keys_are_replaced_not_iterated() -> None:
    from traigent.api import config_builder as cb
    from traigent.api import functions as fn

    saved = {
        k: dict(v) if isinstance(v, dict) else v for k, v in fn._GLOBAL_CONFIG.items()
    }
    try:
        fn._GLOBAL_CONFIG["api_keys"] = f"sk-{CANARY}"
        for view in (fn.get_global_config(), cb.get_global_config()):
            assert f"sk-{CANARY}" not in repr(view)
            assert view["api_keys"] == fn._CONFIGURED_KEY_PLACEHOLDER
    finally:
        fn._GLOBAL_CONFIG.clear()
        fn._GLOBAL_CONFIG.update(saved)


@pytest.mark.timeout(30)
def test_email_pattern_is_linear_and_still_redacts() -> None:
    redact_sensitive_text("a." * 400_000)
    assert redact_sensitive_text("mail bob.smith+x@example.co.uk now") == (
        "mail [REDACTED:email] now"
    )


def test_batch_failure_logs_redacted_message_and_message_free_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import asyncio
    import logging

    from traigent.optimizers.batch_optimizers import (
        BatchOptimizationConfig,
        ParallelBatchOptimizer,
    )
    from traigent.optimizers.grid import GridSearchOptimizer

    class Boom:
        async def invoke_batch(self, func, config, batch):
            raise RuntimeError(f"upstream said password={CANARY}")

        async def invoke(self, func, config, data):
            raise RuntimeError(f"upstream said password={CANARY}")

    optimizer = ParallelBatchOptimizer(
        base_optimizer=GridSearchOptimizer({"a": [1]}, ["accuracy"]),
        batch_config=BatchOptimizationConfig(max_parallel_trials=1, batch_size=1),
        objectives=["accuracy"],
    )
    from traigent.evaluators.base import Dataset, EvaluationExample

    dataset = Dataset(
        examples=[EvaluationExample(input_data={"v": 1}, expected_output="x")],
        name="d",
    )
    with caplog.at_level(logging.DEBUG):
        trial = asyncio.run(
            optimizer._run_single_trial(
                {"a": 1},
                lambda: None,
                dataset,
                Boom(),
                object(),  # type: ignore[arg-type]
            )
        )
    assert trial.metadata.get("failed")
    assert CANARY not in caplog.text
    assert "Failure traceback frames" in caplog.text


def test_sanitize_for_logging_keeps_numeric_tokens_breakdown_masks_the_rest() -> None:
    usage = {"tokens": {"input": 100, "output": 10, "total": 110}}
    assert sanitize_for_logging(usage) == usage
    masked = sanitize_for_logging({"tokens": {"input": "sk-abc", "total": 1}})
    assert "sk-abc" not in repr(masked)
    assert "sk-abc" not in repr(sanitize_for_logging({"tokens": CANARY}))


# --------------------------------------------- separators, userinfo, quotes


@pytest.mark.parametrize("sep", ["=>", ":=", "==", "->", " => ", " := ", " == "])
def test_authorization_header_with_every_assignment_separator_is_masked(
    sep: str,
) -> None:
    text = f"authorization{sep}Basic {CANARY}"
    assert CANARY not in redact_credential_text(text)
    assert CANARY not in redact_sensitive_text(text)
    assert CANARY not in repr(redact_mapping_for_log({"msg": text}))


@pytest.mark.parametrize(
    "text",
    [
        f"postgresql://user:p@ss{CANARY}@host/db",
        f"postgresql://user:p@ss@{CANARY}@host:5432/db",
        f"redis://:{CANARY}@@host/0",
    ],
)
def test_url_userinfo_is_masked_to_the_last_at_sign(text: str) -> None:
    out = redact_credential_text(text)
    assert CANARY not in out
    assert "p@ss" not in out
    assert "@host" in out


@pytest.mark.parametrize("quote", ['"""', "'''"])
def test_triple_quoted_values_are_fully_masked(quote: str) -> None:
    text = f"password = {quote}hunter2 {CANARY}{quote}"
    out = redact_credential_text(text)
    assert "hunter2" not in out and CANARY not in out
    assert quote not in out.replace(CANARY, "")
    unterminated = redact_credential_text(f"password = {quote}hunter2 {CANARY}")
    assert "hunter2" not in unterminated and CANARY not in unterminated


@pytest.mark.parametrize(
    "key", [("api_key",), ("db", "password"), frozenset({"token"})]
)
def test_composite_dict_keys_are_name_tested(key: object) -> None:
    out = redact_mapping_for_log({key: CANARY})
    assert CANARY not in repr(out)
    assert CANARY not in repr(sanitize_for_logging({key: CANARY}))


def test_composite_dict_key_with_harmless_names_keeps_its_value() -> None:
    out = redact_mapping_for_log({("run", "id"): "r-1"})
    assert "r-1" in repr(out)
