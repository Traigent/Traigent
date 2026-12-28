"""The log redactor never raises, scrubs object leaves and keys, and the CLI masks configs."""

from __future__ import annotations

import collections
import dataclasses
import enum
import json
import os
import subprocess
import sys
import textwrap
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from traigent.api.types import OptimizationResult, OptimizationStatus
from traigent.security.redaction import (
    LOG_REDACTION_MARKER,
    redact_credential_text,
    redact_mapping_for_log,
)
from traigent.utils.optimization_logger import sanitize_for_logging

C = "Zq9CANARYsecretVALUE77"  # pragma: allowlist secret
MASK = "***REDACTED***"


class TestWalkNeverRaises:
    def test_namedtuple_keeps_its_type(self) -> None:
        Pt = collections.namedtuple("Pt", "model api_key")
        out = redact_mapping_for_log({"p": Pt("m", f"api_key={C}")})
        assert isinstance(out["p"], Pt) and out["p"].model == "m"
        assert C not in json.dumps(out)

    def test_frozenset_of_frozen_dataclasses_becomes_a_list(self) -> None:
        @dataclasses.dataclass(frozen=True)
        class Cred:
            api_key: str

        out = redact_mapping_for_log({"s": frozenset({Cred(C)})})
        assert out == {"s": [{"api_key": MASK}]}

    def test_set_of_strings_is_scrubbed(self) -> None:
        out = redact_mapping_for_log({"s": {f"password={C}"}})
        assert C not in json.dumps(out)

    def test_object_whose_repr_raises_fails_closed(self) -> None:
        class Bad:
            def __repr__(self) -> str:
                raise RuntimeError("boom")

        assert redact_mapping_for_log({"o": Bad()}) == {"o": LOG_REDACTION_MARKER}

    def test_object_whose_model_dump_raises_fails_closed(self) -> None:
        class Bad:
            def model_dump(self) -> dict[str, Any]:
                raise ValueError("boom")

        assert redact_mapping_for_log([Bad()]) == [LOG_REDACTION_MARKER]


class TestObjectLeavesAndKeys:
    def test_pydantic_model_is_walked_by_field_name(self) -> None:
        pydantic = pytest.importorskip("pydantic")

        class Provider(pydantic.BaseModel):
            api_key: str
            model: str = "m"

        out = redact_mapping_for_log({"opt": Provider(api_key=C)})
        assert C not in json.dumps(out, default=str)
        assert out["opt"]["model"] == "m"

    def test_plain_object_with_secret_in_repr_is_scrubbed(self) -> None:
        class Prov:
            def __repr__(self) -> str:
                return f"Prov(api_key={C!r})"

        out = redact_mapping_for_log({"o": Prov()})
        assert C not in json.dumps(out, default=str)

    def test_enum_with_secret_value_is_scrubbed(self) -> None:
        class Mode(enum.Enum):
            A = f"password={C}"

        out = redact_mapping_for_log({"m": Mode.A})
        assert C not in repr(out)

    def test_tuple_key_is_scrubbed(self) -> None:
        out = redact_mapping_for_log({(f"api_key={C}", 1): "v"})
        assert C not in repr(out)

    def test_harmless_object_keeps_identity(self) -> None:
        class Plain:
            pass

        plain = Plain()
        assert redact_mapping_for_log({"o": plain})["o"] is plain
        assert redact_mapping_for_log({(1, 2): "v"}) == {(1, 2): "v"}

    def test_str_is_never_called_on_unknown_leaf(self) -> None:
        class Odd:
            def __str__(self) -> str:  # pragma: no cover - must not be called
                raise AssertionError("str() called")

        odd = Odd()
        assert redact_mapping_for_log({"o": odd})["o"] is odd


class TestSanitizeForLoggingGenericObject:
    def test_object_str_with_secret_is_scrubbed(self) -> None:
        class Obj:
            def __str__(self) -> str:
                return f"token={C}"

        out = sanitize_for_logging({"o": Obj()})
        assert C not in json.dumps(out, default=str)


@pytest.mark.parametrize(
    "text",
    [
        f"password => {C}",
        f"password == {C}",
        f"password := {C}",
        f"curl -u user:{C} http://example.test",
        f"curl --user 'user:{C}' http://example.test",
        f"curl --user=user:{C} http://example.test",
        f"auth=('user','{C}')",
        f"requests.get(u, auth=HTTPBasicAuth('user','{C}'))",
        f'[["api_key","{C}"]]',
        f"[('X-Api-Key', '{C}')]",
    ],
)
def test_text_forms_are_masked(text: str) -> None:
    assert C not in redact_credential_text(text)


def test_authorization_header_pair_is_masked() -> None:
    low_entropy = "hunter2pw"  # pragma: allowlist secret
    out = redact_credential_text(f'[("Authorization","Bearer {low_entropy}")]')
    assert low_entropy not in out


@pytest.mark.parametrize(
    "text",
    ["curl -u alice http://x", "[('model', 'gpt-4o')]", "api_key=get_key()"],
)
def test_text_forms_keep_non_secrets(text: str) -> None:
    assert redact_credential_text(text) == text


@pytest.mark.parametrize(
    "build",
    [
        lambda n: "-u " + "a:" * n,
        lambda n: "auth=(" + "(" * n,
        lambda n: "password" + " =>" * n,
        lambda n: "password=a(" * n,
        lambda n: "[('k' , " * n,
    ],
)
def test_new_text_patterns_are_linear(build: Any) -> None:
    def cost(n: int) -> float:
        text = build(n)
        start = time.perf_counter()
        redact_credential_text(text)
        return time.perf_counter() - start

    cost(2_000)  # warm up
    small, large = cost(20_000), cost(160_000)
    assert large < max(small, 0.005) * 40  # 8x input; quadratic would be 64x


def _result(config: dict[str, Any]) -> OptimizationResult:
    return OptimizationResult(
        trials=[],
        best_config=config,
        best_score=0.5,
        optimization_id="o1",
        duration=1.0,
        convergence_info={},
        status=OptimizationStatus.COMPLETED,
        objectives=["accuracy"],
        algorithm="grid",
        timestamp=datetime.now(UTC),
    )


def test_cli_result_display_masks_best_config(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from traigent.cli import main as cli_main

    class _Persistence:
        def save_result(self, *args: Any, **kwargs: Any) -> str:
            return "x"

    try:
        cli_main._display_optimization_result(
            "f", _result({"model": "m", "api_key": C}), _Persistence(), "grid", 1
        )
    except Exception:  # noqa: BLE001 - only the echoed text matters here
        pass
    captured = capsys.readouterr()
    assert "Best config" in captured.out
    assert C not in captured.out + captured.err


def test_cli_session_summary_masks_best_config(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from traigent.cli import local_commands

    class _Storage:
        def get_session_summary(self, _id: str) -> Any:
            return None

    class _Config:
        def is_local_mode(self) -> bool:
            return False

    class _Session:
        function_name = "f"
        status = "running"
        completed_trials = 1
        best_score = None
        baseline_score = None
        best_config = {"model": "m", "api_key": C}

    local_commands._echo_session_summary(_Session(), _Storage(), "s1", _Config())
    out = capsys.readouterr().out
    assert "Best Config" in out
    assert C not in out


def test_grid_run_with_namedtuple_in_space_completes_every_trial(
    tmp_path: Path,
) -> None:
    (tmp_path / "ds.jsonl").write_text('{"input": {"text": "hi"}, "output": "ok"}\n')
    script = tmp_path / "run.py"
    script.write_text(
        textwrap.dedent(
            """
            import asyncio, collections
            import traigent
            from traigent.utils.callbacks import (
                DetailedProgressCallback,
                LoggingCallback,
            )

            Pt = collections.namedtuple("Pt", "model temp")
            space = {"model": ["a", "b"], "opt": [None, Pt("x", 0.1)]}

            @traigent.optimize(
                eval_dataset="ds.jsonl", objectives=["accuracy"],
                configuration_space=space, offline=True, algorithm="grid",
                max_trials=4,
            )
            def f(text):
                return "ok"

            r = asyncio.run(f.optimize(callbacks=[
                DetailedProgressCallback(show_config_details=True), LoggingCallback()
            ]))
            print("TRIALS", len(r.trials))
            """
        )
    )
    env = {
        **os.environ,
        "TRAIGENT_MOCK_LLM": "true",
        "TRAIGENT_OFFLINE_MODE": "true",
        "TRAIGENT_RESULTS_FOLDER": str(tmp_path / "res"),
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert "TRIALS 4" in proc.stdout, proc.stdout[-800:] + proc.stderr[-800:]


class TestNamedtupleFieldNames:
    def test_bare_secret_under_secret_named_field_is_masked(self) -> None:
        Creds = collections.namedtuple("Creds", "user password")
        out = redact_mapping_for_log({"c": Creds("bob", C)})
        assert C not in json.dumps(out)
        assert out["c"].user == "bob" and out["c"].password == MASK

    def test_sanitizer_maps_namedtuple_by_field_name(self) -> None:
        Creds = collections.namedtuple("Creds", "user password")
        out = sanitize_for_logging({"c": Creds("bob", C)})
        assert C not in json.dumps(out)
        assert out["c"]["user"] == "bob"


class TestHiddenFields:
    def _config(self) -> Any:
        from traigent.cloud.auth import APIKey

        key = APIKey(key=C, name="n", created_at=datetime.now(UTC))
        return {"cfg": {"key": key}}

    def test_redactor_does_not_emit_hidden_dataclass_field(self) -> None:
        assert C not in json.dumps(redact_mapping_for_log(self._config()), default=str)

    def test_sanitizer_does_not_emit_hidden_dataclass_field(self) -> None:
        assert C not in json.dumps(sanitize_for_logging(self._config()), default=str)

    def test_hidden_field_with_innocuous_name_is_masked(self) -> None:
        @dataclasses.dataclass
        class Holder:
            shown: str = "ok"
            hidden: str = dataclasses.field(default=C, repr=False)

        for out in (
            redact_mapping_for_log({"h": Holder()}),
            sanitize_for_logging({"h": Holder()}),
        ):
            assert C not in json.dumps(out)
            assert out["h"]["shown"] == "ok"

    def test_class_level_repr_false_uses_the_class_repr(self) -> None:
        @dataclasses.dataclass(repr=False)
        class Own:
            secretish: str = C

            def __repr__(self) -> str:
                return "Own(<hidden>)"

        for out in (
            redact_mapping_for_log({"o": Own()}),
            sanitize_for_logging({"o": Own()}),
        ):
            assert str(out["o"]) == "Own(<hidden>)"
            assert C not in repr(out)

    def test_pydantic_field_repr_false_is_masked(self) -> None:
        pydantic = pytest.importorskip("pydantic")

        class M(pydantic.BaseModel):
            shown: str = "ok"
            hidden: str = pydantic.Field(default=C, repr=False)

        out = redact_mapping_for_log({"m": M()})
        assert C not in json.dumps(out)
        assert out["m"]["shown"] == "ok"


class TestPerEntryFailClosed:
    def test_mapping_with_failing_leaf_still_returns_a_dict(self) -> None:
        class Bad:
            def model_dump(self) -> dict[str, Any]:
                raise ValueError("boom")

        out = redact_mapping_for_log({"a": 1, "bad": Bad(), "b": "x"})
        assert out == {"a": 1, "bad": MASK, "b": "x"}

    def test_trial_start_callback_does_not_raise(self) -> None:
        from traigent.utils.callbacks import DetailedProgressCallback

        class Bad:
            def model_dump(self) -> dict[str, Any]:
                raise ValueError("boom")

        cb = DetailedProgressCallback()
        cb.on_trial_start(1, {"a": 1, "bad": Bad()})


@pytest.mark.parametrize(
    "key",
    ["stop_token", "eos_token", "special_tokens", "token_healing", "bos_token_id"],
)
def test_token_knobs_are_not_masked(key: str) -> None:
    assert redact_mapping_for_log({key: "</s>"}) == {key: "</s>"}


@pytest.mark.parametrize(
    "key", ["auth_token", "auth_mode", "cookie_jar", "access_token"]
)
def test_auth_and_cookie_knobs_stay_masked(key: str) -> None:
    assert redact_mapping_for_log({key: "v"}) == {key: MASK}


class _Field(enum.Enum):
    PW = "password"


def test_bytes_and_enum_secret_keys_are_masked() -> None:
    out = redact_mapping_for_log({b"password": C, _Field.PW: C, _Field.PW.name: "x"})
    assert C not in repr(out)
    out2 = redact_mapping_for_log({_Field.PW: C})
    assert list(out2.values()) == [MASK]
    assert C not in repr(sanitize_for_logging({b"password": C, _Field.PW: C}))
