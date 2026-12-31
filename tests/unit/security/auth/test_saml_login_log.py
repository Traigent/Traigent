"""What a SAML login writes to the log and into its error."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from traigent.security.auth import saml as saml_module
from traigent.utils.exceptions import AuthenticationError

MARKER = "harmless-marker-7f3a"


def _provider(
    monkeypatch: pytest.MonkeyPatch, auth: MagicMock
) -> tuple[saml_module.SAMLAuthProvider, MagicMock]:
    """A provider around a fake SAML library, and the logger it writes to."""
    monkeypatch.setattr(saml_module, "SAML_AVAILABLE", True)
    monkeypatch.setattr(saml_module, "OneLogin_Saml2_Auth", lambda *_: auth)
    logger = MagicMock()
    monkeypatch.setattr(saml_module, "logger", logger)
    provider = saml_module.SAMLAuthProvider(
        {
            "sp": {
                "entityId": "sp",
                "assertionConsumerService": {"url": "https://example.com/acs"},
            },
            "idp": {
                "entityId": "https://idp.example.com",
                "singleSignOnService": {"url": "https://idp.example.com/sso"},
                "x509cert": "not-a-real-certificate",
            },
        }
    )
    return provider, logger


def test_successful_login_does_not_log_the_username(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth = MagicMock()
    auth.is_authenticated.return_value = True
    auth.get_attributes.return_value = {"uid": [MARKER], "roles": ["user"]}
    auth.get_nameid.return_value = "user-1"
    auth.get_nameid_format.return_value = "unspecified"
    auth.get_session_index.return_value = "session-1"
    provider, logger = _provider(monkeypatch, auth)

    user = provider.authenticate_saml({}, "encoded-assertion")

    assert user is not None and user.username == MARKER
    assert logger.info.called, "the success is still logged"
    # A plain flag, so a failure does not print the log records.
    leaked = MARKER in str(logger.method_calls)
    assert not leaked, "the username reached the log"


def test_rejected_response_does_not_log_the_library_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth = MagicMock()
    auth.is_authenticated.return_value = False
    auth.get_errors.return_value = [MARKER]
    provider, logger = _provider(monkeypatch, auth)

    assert provider.authenticate_saml({}, "encoded-assertion") is None

    assert logger.warning.called, "the failure is still logged"
    leaked = MARKER in str(logger.method_calls)
    assert not leaked, "the library's error text reached the log"


def test_library_exception_text_is_not_logged_or_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth = MagicMock()
    auth.process_response.side_effect = RuntimeError(MARKER)
    provider, logger = _provider(monkeypatch, auth)

    with pytest.raises(AuthenticationError) as raised:
        provider.authenticate_saml({}, "encoded-assertion")

    assert logger.error.called, "the failure is still logged"
    assert "RuntimeError" in str(logger.method_calls)
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
    leaked = MARKER in str(logger.method_calls) or MARKER in str(raised.value)
    assert not leaked, "the library's text reached the log or the error"
