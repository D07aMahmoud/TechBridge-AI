import logging
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from app.core.exceptions import (
    AIProviderAuthError,
    AIProviderError,
    AIResponseError,
    ConfigurationError,
)
from app.services.llm_provider import LLMProvider, LLMRequest, StructuredLLMProvider
from app.services.provider_registry import ProviderRegistry
from app.services.providers import ollama_adapter as ollama_module
from app.services.providers.ollama_adapter import OllamaAdapter


@pytest.fixture(autouse=True)
def block_live_requests(monkeypatch):
    """Ensure zero real HTTP requests occur in offline Ollama/registry tests."""

    def _forbid_post(*args, **kwargs):
        raise AssertionError("Live HTTP requests must not be called in offline tests.")

    monkeypatch.setattr(ollama_module.requests, "post", _forbid_post)


def test_ollama_adapter_protocol_and_success(monkeypatch):
    monkeypatch.setenv("OLLAMA_ENABLED", "true")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1")

    mock_response = SimpleNamespace(
        status_code=200,
        json=lambda: {"response": '{"result": "Correct"}'},
    )
    post_spy = MagicMock(return_value=mock_response)
    monkeypatch.setattr(ollama_module.requests, "post", post_spy)

    adapter = OllamaAdapter()
    assert isinstance(adapter, LLMProvider)
    assert isinstance(adapter, StructuredLLMProvider)
    assert adapter.capabilities.is_local is True

    result = adapter.generate(
        LLMRequest(prompt="Evaluate SQL", json_mode=True, temperature=0.2)
    )
    assert result.text == '{"result": "Correct"}'
    assert result.provider == "ollama"
    assert result.model == "llama3.1"

    post_spy.assert_called_once()
    call_url = post_spy.call_args.args[0]
    call_kwargs = post_spy.call_args.kwargs
    assert call_url == "http://localhost:11434/api/generate"
    assert call_kwargs["json"]["format"] == "json"
    assert call_kwargs["json"]["options"] == {"temperature": 0.2}
    assert call_kwargs["timeout"][0] <= 2.0


def test_ollama_unreachable_or_timeout_raises_ai_provider_error(monkeypatch):
    monkeypatch.setenv("OLLAMA_ENABLED", "true")
    monkeypatch.setattr(
        ollama_module.requests,
        "post",
        MagicMock(side_effect=requests.ConnectionError("Connection refused")),
    )

    adapter = OllamaAdapter()
    with pytest.raises(AIProviderError, match="ConnectionError"):
        adapter.generate_response("Hello")


def test_ollama_http_errors_and_empty_responses(monkeypatch):
    monkeypatch.setenv("OLLAMA_ENABLED", "true")
    adapter = OllamaAdapter()

    monkeypatch.setattr(
        ollama_module.requests,
        "post",
        MagicMock(return_value=SimpleNamespace(status_code=401, json=lambda: {})),
    )
    with pytest.raises(AIProviderAuthError):
        adapter.generate_response("Hello")

    monkeypatch.setattr(
        ollama_module.requests,
        "post",
        MagicMock(return_value=SimpleNamespace(status_code=503, json=lambda: {})),
    )
    with pytest.raises(AIProviderError):
        adapter.generate_response("Hello")

    monkeypatch.setattr(
        ollama_module.requests,
        "post",
        MagicMock(return_value=SimpleNamespace(status_code=200, json=lambda: {"response": "   "})),
    )
    with pytest.raises(AIResponseError):
        adapter.generate_response("Hello")


def test_ollama_disabled_by_default_and_empty_prompt(monkeypatch):
    monkeypatch.delenv("OLLAMA_ENABLED", raising=False)
    adapter = OllamaAdapter()

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        adapter.generate_response("   ")

    with pytest.raises(ConfigurationError, match="OLLAMA_ENABLED=true"):
        adapter.generate_response("Hello")

    monkeypatch.setenv("OLLAMA_ENABLED", "false")
    with pytest.raises(ConfigurationError, match="disabled"):
        adapter.generate_response("Hello")


def test_provider_registry_no_network_checks_and_cloud_optional(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_ENABLED", raising=False)

    registry = ProviderRegistry()

    assert registry.list_providers() == ["gemini", "openai", "groq", "ollama"]
    assert registry.is_available("gemini") is False
    assert registry.is_available("openai") is False
    assert registry.is_available("groq") is False
    assert registry.is_available("ollama") is False
    assert registry.get_available_providers() == []

    monkeypatch.setenv("OLLAMA_ENABLED", "true")
    assert registry.is_available("ollama") is True
    assert registry.get_available_providers() == ["ollama"]
    assert registry.get_capabilities("ollama").is_local is True

    # With API key set, OpenAI is still unavailable if optional 'openai' SDK is absent
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-SyntheticRegistryTestKey12345")
    monkeypatch.setitem(sys.modules, "openai", None)
    assert registry.is_available("openai") is False
    diag_missing = registry.diagnose_availability("openai")
    assert diag_missing["dependency_installed"] is False
    assert "not installed" in str(diag_missing["reason"])

    # Only when BOTH key AND SDK (and enabled flag) are present is OpenAI available
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=MagicMock()))
    assert registry.is_available("openai") is True
    assert "openai" in registry.get_available_providers()

    monkeypatch.setenv("OPENAI_ENABLED", "false")
    assert registry.is_available("openai") is False

    # Model 404 or malformed JSON in Ollama is classified cleanly
    monkeypatch.setenv("OLLAMA_ENABLED", "true")
    ollama_adapter = OllamaAdapter()
    monkeypatch.setattr(
        ollama_module.requests,
        "post",
        MagicMock(return_value=SimpleNamespace(status_code=404, json=lambda: {})),
    )
    with pytest.raises(AIProviderError, match="404"):
        ollama_adapter.generate_response("Hello")

    monkeypatch.setattr(
        ollama_module.requests,
        "post",
        MagicMock(
            return_value=SimpleNamespace(
                status_code=200,
                json=lambda: (_ for _ in ()).throw(ValueError("bad json")),
            )
        ),
    )
    with pytest.raises(AIResponseError, match="malformed JSON"):
        ollama_adapter.generate_response("Hello")

    with pytest.raises(ConfigurationError, match="Unknown LLM provider"):
        registry.get_provider("anthropic")
