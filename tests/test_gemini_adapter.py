import logging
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
from app.services import gemini_adapter as adapter_module
from app.services.gemini_adapter import GeminiAdapter
from app.services.llm_provider import (
    LLMProvider,
    LLMRequest,
    LLMResponse,
    StructuredLLMProvider,
)


@pytest.fixture(autouse=True)
def block_live_genai_client(monkeypatch):
    """Ensure zero live google.genai.Client calls can occur in offline tests."""

    def _forbid_live_client(*args, **kwargs):
        raise AssertionError("Live genai.Client must not be called in offline tests.")

    monkeypatch.setattr(adapter_module.genai, "Client", _forbid_live_client)


def test_adapter_instantiation_without_api_key_and_protocol(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    adapter = GeminiAdapter()

    assert isinstance(adapter, LLMProvider)
    assert adapter._client is None
    assert adapter.model


def test_lazy_client_initialization_and_caching(monkeypatch):
    synthetic_key = "AIzaSySyntheticLazyInitKey1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", synthetic_key)

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Mocked reply"
    )
    client_factory = MagicMock(return_value=mock_client)
    monkeypatch.setattr(adapter_module.genai, "Client", client_factory)

    adapter = GeminiAdapter()
    client_factory.assert_not_called()

    first = adapter.generate_response("First prompt")
    second = adapter.generate_response("Second prompt")

    assert first == "Mocked reply"
    assert second == "Mocked reply"
    client_factory.assert_called_once_with(api_key=synthetic_key)
    assert mock_client.models.generate_content.call_count == 2


@pytest.mark.parametrize(
    "bad_key",
    [None, "", "   ", "your-gemini-api-key-here", "changeme"],
)
def test_missing_or_invalid_api_key_raises_configuration_error(monkeypatch, bad_key):
    if bad_key is None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_KEY", bad_key)

    adapter = GeminiAdapter()

    with pytest.raises(ConfigurationError):
        adapter._get_client()

    with pytest.raises(ConfigurationError):
        adapter.generate_response("Hello")


def test_blank_model_raises_configuration_error_on_call(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticValidKey1234567890")
    adapter = GeminiAdapter(model="   ")

    with pytest.raises(ConfigurationError, match="GEMINI_MODEL"):
        adapter.generate_response("Hello")


@pytest.mark.parametrize("bad_prompt", ["", "   ", "\n\t", None])
def test_empty_prompt_rejected_without_client_init(monkeypatch, bad_prompt):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client_factory = MagicMock()
    monkeypatch.setattr(adapter_module.genai, "Client", client_factory)

    adapter = GeminiAdapter()

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        adapter.generate_response(bad_prompt)  # type: ignore[arg-type]

    client_factory.assert_not_called()


def test_successful_mocked_gemini_response(monkeypatch):
    synthetic_key = "AIzaSySyntheticSuccessKey1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", synthetic_key)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="SQL stands for Structured Query Language."
    )
    client_factory = MagicMock(return_value=mock_client)
    monkeypatch.setattr(adapter_module.genai, "Client", client_factory)

    adapter = GeminiAdapter()
    result = adapter.generate_response("Explain SQL.")

    assert result == "SQL stands for Structured Query Language."
    client_factory.assert_called_once_with(api_key=synthetic_key)
    mock_client.models.generate_content.assert_called_once_with(
        model="gemini-2.5-flash",
        contents="Explain SQL.",
    )


@pytest.mark.parametrize(
    "mock_response",
    [
        None,
        SimpleNamespace(text=None),
        SimpleNamespace(text=""),
        SimpleNamespace(text="   \n\t  "),
        SimpleNamespace(text=123),
    ],
)
def test_empty_or_invalid_response_raises_ai_response_error(monkeypatch, mock_response):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticEmptyRespKey123456789")

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response
    monkeypatch.setattr(adapter_module.genai, "Client", MagicMock(return_value=mock_client))

    adapter = GeminiAdapter()

    with pytest.raises(AIResponseError):
        adapter.generate_response("Explain SQL.")


def test_mocked_sdk_generate_exception_wrapped_in_ai_provider_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticErrKey123456789012")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("Upstream timeout")
    monkeypatch.setattr(adapter_module.genai, "Client", MagicMock(return_value=mock_client))

    adapter = GeminiAdapter()

    with pytest.raises(AIProviderError, match="RuntimeError"):
        adapter.generate_response("Explain SQL.")


def test_mocked_sdk_client_init_exception_wrapped_in_ai_provider_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticInitErrKey123456789")
    monkeypatch.setattr(
        adapter_module.genai,
        "Client",
        MagicMock(side_effect=OSError("Transport init failed")),
    )

    adapter = GeminiAdapter()

    with pytest.raises(AIProviderError, match="OSError"):
        adapter.generate_response("Explain SQL.")


def test_secret_redaction_in_exception_and_logs(monkeypatch, caplog):
    synthetic_key = "AIzaSySyntheticLeakTestKey1234567890"
    bearer_token = "tok_synthetic_secret_98765"
    monkeypatch.setenv("GEMINI_API_KEY", synthetic_key)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError(
        f"HTTP 403 for https://generativelanguage.googleapis.com/v1?key={synthetic_key} "
        f"with Authorization: Bearer {bearer_token} and GEMINI_API_KEY={synthetic_key}"
    )
    monkeypatch.setattr(adapter_module.genai, "Client", MagicMock(return_value=mock_client))

    adapter = GeminiAdapter()

    with caplog.at_level(logging.ERROR, logger=adapter_module.logger.name):
        with pytest.raises(AIProviderError) as exc_info:
            adapter.generate_response("Explain SQL.")

    err_message = str(exc_info.value)
    assert synthetic_key not in err_message
    assert bearer_token not in err_message
    assert "generativelanguage.googleapis.com" not in err_message

    assert synthetic_key not in caplog.text
    assert bearer_token not in caplog.text
    assert REDACTED in caplog.text


def test_gemini_adapter_structured_json_mode_and_auth_error(monkeypatch):
    synthetic_key = "AIzaSySyntheticStructuredKey123456789"
    monkeypatch.setenv("GEMINI_API_KEY", synthetic_key)

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text='{"result": "Correct"}'
    )
    monkeypatch.setattr(adapter_module.genai, "Client", MagicMock(return_value=mock_client))

    adapter = GeminiAdapter()
    assert isinstance(adapter, StructuredLLMProvider)

    resp = adapter.generate(
        LLMRequest(prompt="Return JSON", task_type="exam_analysis", json_mode=True)
    )
    assert isinstance(resp, LLMResponse)
    assert resp.provider == "gemini"
    assert resp.text == '{"result": "Correct"}'
    mock_client.models.generate_content.assert_called_once_with(
        model=adapter.model,
        contents="Return JSON",
        config={"response_mime_type": "application/json"},
    )

    class FakeUnauthorizedError(Exception):
        status_code = 401

    mock_client.models.generate_content.side_effect = FakeUnauthorizedError("bad key")
    with pytest.raises(AIProviderAuthError):
        adapter.generate_response("Hello")

