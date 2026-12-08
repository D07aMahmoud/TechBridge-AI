import logging
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.core.exceptions import (
    AIProviderAuthError,
    AIProviderError,
    AIResponseError,
    ConfigurationError,
)
from app.core.logging import REDACTED
from app.services.llm_provider import LLMProvider, LLMRequest, StructuredLLMProvider
from app.services.providers.groq_adapter import GroqAdapter
from app.services.providers.openai_adapter import OpenAIAdapter


@pytest.mark.parametrize(
    ("adapter_cls", "env_key", "sdk_name", "client_attr", "synthetic_key", "expected_model"),
    [
        (
            OpenAIAdapter,
            "OPENAI_API_KEY",
            "openai",
            "OpenAI",
            "sk-proj-SyntheticOpenAIKey1234567890",
            "gpt-4o-mini",
        ),
        (
            GroqAdapter,
            "GROQ_API_KEY",
            "groq",
            "Groq",
            "gsk_SyntheticGroqKey1234567890abcdef",
            "llama-3.3-70b-versatile",
        ),
    ],
)
def test_openai_and_groq_lazy_sdk_and_success(
    monkeypatch,
    adapter_cls,
    env_key,
    sdk_name,
    client_attr,
    synthetic_key,
    expected_model,
):
    monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setitem(sys.modules, sdk_name, None)

    # Instantiation works even when SDK is absent and key is missing
    adapter = adapter_cls()
    assert isinstance(adapter, LLMProvider)
    assert isinstance(adapter, StructuredLLMProvider)
    assert adapter._client is None

    # Missing key fails lazily at call time before attempting SDK import
    with pytest.raises(ConfigurationError, match=env_key):
        adapter.generate_response("Hello")

    # With key present and SDK missing, raises AIProviderError with install/config instructions
    monkeypatch.setenv(env_key, synthetic_key)
    with pytest.raises(AIProviderError) as missing_sdk_exc:
        adapter.generate_response("Hello")
    assert sdk_name in str(missing_sdk_exc.value)
    assert env_key in str(missing_sdk_exc.value)
    assert "not installed" in str(missing_sdk_exc.value)

    # With mocked optional SDK, lazy client init + JSON mode + usage + base_url/timeout work
    monkeypatch.setenv(f"{adapter.name.upper()}_BASE_URL", "https://custom.endpoint.test/v1/")
    monkeypatch.setenv(f"{adapter.name.upper()}_TIMEOUT_SECONDS", "12.5")

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=SimpleNamespace(prompt_tokens=15, completion_tokens=8, total_tokens=23),
    )
    client_factory = MagicMock(return_value=mock_client)
    fake_sdk = types.SimpleNamespace(**{client_attr: client_factory})
    monkeypatch.setitem(sys.modules, sdk_name, fake_sdk)

    res1 = adapter.generate(
        LLMRequest(prompt="Return JSON", json_mode=True, temperature=0.1)
    )
    res2 = adapter.generate_response("Second call")

    assert res1.text == '{"ok": true}'
    assert res1.provider == adapter.name
    assert res1.model == expected_model
    assert res1.metadata == {"input_tokens": 15, "output_tokens": 8, "total_tokens": 23}
    assert res2 == '{"ok": true}'
    client_factory.assert_called_once_with(
        api_key=synthetic_key,
        base_url="https://custom.endpoint.test/v1",
    )
    assert mock_client.chat.completions.create.call_count == 2
    first_kwargs = mock_client.chat.completions.create.call_args_list[0].kwargs
    assert first_kwargs["response_format"] == {"type": "json_object"}
    assert first_kwargs["temperature"] == 0.1
    assert first_kwargs["timeout"] == 12.5

    # Explicit disable flag prevents calls
    monkeypatch.setenv(f"{adapter.name.upper()}_ENABLED", "false")
    with pytest.raises(ConfigurationError, match="disabled"):
        adapter.generate_response("Blocked when disabled")


@pytest.mark.parametrize(
    ("adapter_cls", "env_key", "sdk_name", "client_attr", "synthetic_key"),
    [
        (
            OpenAIAdapter,
            "OPENAI_API_KEY",
            "openai",
            "OpenAI",
            "sk-proj-SyntheticOpenAIErr1234567890",
        ),
        (
            GroqAdapter,
            "GROQ_API_KEY",
            "groq",
            "Groq",
            "gsk_SyntheticGroqErr1234567890abcdef",
        ),
    ],
)
def test_openai_and_groq_errors_and_secret_redaction(
    monkeypatch,
    caplog,
    adapter_cls,
    env_key,
    sdk_name,
    client_attr,
    synthetic_key,
):
    monkeypatch.setenv(env_key, synthetic_key)

    mock_client = MagicMock()
    fake_sdk = types.SimpleNamespace(**{client_attr: MagicMock(return_value=mock_client)})
    monkeypatch.setitem(sys.modules, sdk_name, fake_sdk)

    adapter = adapter_cls()

    # Empty prompt rejected before client call
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        adapter.generate_response("   ")

    # Empty response -> AIResponseError
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="   "))]
    )
    with pytest.raises(AIResponseError):
        adapter.generate_response("Hello")

    # 401 -> AIProviderAuthError
    class FakeAuthError(Exception):
        status_code = 401

    mock_client.chat.completions.create.side_effect = FakeAuthError(
        f"Invalid {env_key}={synthetic_key}"
    )
    with caplog.at_level(logging.ERROR, logger=adapter._logger.name):
        with pytest.raises(AIProviderAuthError) as auth_exc:
            adapter.generate_response("Hello")

    assert synthetic_key not in str(auth_exc.value)
    assert synthetic_key not in caplog.text
    assert REDACTED in caplog.text

    # 503 -> AIProviderError (retryable/fallback-eligible)
    class FakeUnavailableError(Exception):
        status_code = 503

    mock_client.chat.completions.create.side_effect = FakeUnavailableError("overloaded")
    with pytest.raises(AIProviderError) as err_exc:
        adapter.generate_response("Hello")
    assert not isinstance(err_exc.value, AIProviderAuthError)
