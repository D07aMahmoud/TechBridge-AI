import io
import logging
import sys
import types

import pytest

from app.core.exceptions import (
    AIProviderAuthError,
    AIProviderError,
    AIResponseError,
    AIServiceError,
    ConfigurationError,
    TechBridgeError,
)
from app.core.logging import (
    REDACTED,
    SecretRedactingFilter,
    get_logger,
    redact_secrets,
)


def test_exception_hierarchy_and_value_error_compatibility():
    assert issubclass(TechBridgeError, Exception)
    assert issubclass(ConfigurationError, TechBridgeError)
    assert issubclass(ConfigurationError, ValueError)
    assert issubclass(AIServiceError, TechBridgeError)
    assert issubclass(AIProviderError, AIServiceError)
    assert issubclass(AIProviderAuthError, AIProviderError)
    assert not issubclass(AIProviderAuthError, ValueError)
    assert not issubclass(AIProviderError, ValueError)
    assert issubclass(AIResponseError, AIServiceError)
    assert issubclass(AIResponseError, ValueError)

    with pytest.raises(ValueError):
        raise ConfigurationError("missing configuration")

    with pytest.raises(ValueError):
        raise AIResponseError("empty model response")

    with pytest.raises(TechBridgeError):
        raise AIProviderError("upstream request failed")


@pytest.mark.parametrize(
    ("raw_text", "secret_fragment"),
    [
        ("Key is AIzaSyDummyTestKey1234567890abcd", "AIzaSyDummyTestKey1234567890abcd"),
        ("GEMINI_API_KEY=dummy-secret-value-123", "dummy-secret-value-123"),
        ("GEMINI_API_KEY='quoted-secret-456'", "quoted-secret-456"),
        ("OPENAI_API_KEY=openai-secret-value-123", "openai-secret-value-123"),
        ("GROQ_API_KEY=groq-secret-value-456", "groq-secret-value-456"),
        ("Token sk-proj-SyntheticOpenAIKey1234567890", "sk-proj-SyntheticOpenAIKey1234567890"),
        ("Token gsk_SyntheticGroqKey1234567890abcdef", "gsk_SyntheticGroqKey1234567890abcdef"),
        ("api_key=abc-secret-789", "abc-secret-789"),
        ("API-KEY: colon-secret-000", "colon-secret-000"),
        ("Authorization: Bearer tok_dummy_999.abc-xyz", "tok_dummy_999.abc-xyz"),
        (
            "https://generativelanguage.googleapis.com/v1/models?key=querySecret12345&alt=json",
            "querySecret12345",
        ),
    ],
)
def test_redact_secrets_patterns(raw_text, secret_fragment):
    sanitized = redact_secrets(raw_text)
    assert secret_fragment not in sanitized
    assert REDACTED in sanitized


def test_redact_active_api_key_from_env_and_loaded_config(monkeypatch):
    env_secret = "synthetic-active-env-key-9876"
    cfg_secret = "synthetic-loaded-cfg-key-5432"

    monkeypatch.setenv("GEMINI_API_KEY", env_secret)
    fake_config = types.SimpleNamespace(GEMINI_API_KEY=cfg_secret)
    monkeypatch.setitem(sys.modules, "app.core.config", fake_config)

    sanitized = redact_secrets(
        f"Leak one: {env_secret}; Leak two: {cfg_secret}"
    )
    assert env_secret not in sanitized
    assert cfg_secret not in sanitized
    assert sanitized == f"Leak one: {REDACTED}; Leak two: {REDACTED}"


def test_secret_redacting_filter_scrubs_message_and_args(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-arg-secret-1111")

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s:%(message)s"))
    handler.addFilter(SecretRedactingFilter())

    logger = logging.getLogger("test.secret.filter")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)

    logger.error(
        "Failed AIzaSyDummyMsgKey1234567890xyz with arg=%s meta=%s count=%d exc=%s",
        "api_key=secret-in-arg",
        {"url": "https://example.test/v1?key=url-secret-222", "auth": "Bearer tok123"},
        42,
        RuntimeError("GEMINI_API_KEY=synthetic-arg-secret-1111"),
    )

    output = stream.getvalue()
    assert "AIzaSyDummyMsgKey1234567890xyz" not in output
    assert "secret-in-arg" not in output
    assert "url-secret-222" not in output
    assert "tok123" not in output
    assert "synthetic-arg-secret-1111" not in output
    assert "count=42" in output
    assert REDACTED in output


def test_secret_redacting_filter_dict_args():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(SecretRedactingFilter())

    logger = logging.getLogger("test.secret.dict_args")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)

    logger.warning(
        "Token %(token)s",
        {"token": "Bearer dict-token-value"},
    )

    output = stream.getvalue()
    assert "dict-token-value" not in output
    assert REDACTED in output


def test_get_logger_is_idempotent_and_protects_logs(caplog):
    logger_name = "test.techbridge.get_logger"
    logger = get_logger(logger_name)
    same_logger = get_logger(logger_name)

    assert logger is same_logger
    assert len(logger.handlers) == 1
    assert sum(
        isinstance(f, SecretRedactingFilter) for f in logger.filters
    ) == 1
    assert sum(
        isinstance(f, SecretRedactingFilter) for f in logger.handlers[0].filters
    ) == 1

    with caplog.at_level(logging.INFO, logger=logger_name):
        logger.info("Connecting with ?key=caplog-secret-999")

    assert "caplog-secret-999" not in caplog.text
    assert REDACTED in caplog.text
