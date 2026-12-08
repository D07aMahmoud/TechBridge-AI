from unittest.mock import MagicMock

import pytest

from app.core.exceptions import (
    AIProviderAuthError,
    AIProviderError,
    AIResponseError,
    ConfigurationError,
)
from app.services.llm_provider import (
    LLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderCapabilities,
)
from app.services.llm_router import LLMRouter
from app.services.provider_registry import ProviderRegistry, ProviderSpec


def _make_stub_provider(
    name: str,
    *,
    supports_json_mode: bool = True,
    is_local: bool = False,
    side_effect=None,
    response_text: str = "ok",
):
    provider = MagicMock()
    provider.name = name
    provider.model = f"{name}-model"
    provider.capabilities = ProviderCapabilities(
        supports_json_mode=supports_json_mode,
        is_local=is_local,
    )
    if side_effect is not None:
        provider.generate.side_effect = side_effect
    else:
        provider.generate.return_value = LLMResponse(
            text=response_text,
            provider=name,
            model=f"{name}-model",
        )
    return provider


def test_router_implements_llm_provider_and_skips_unconfigured(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_ENABLED", "true")

    registry = ProviderRegistry()
    ollama_stub = _make_stub_provider("ollama", is_local=True, response_text="Local answer")
    registry.register_instance("ollama", ollama_stub)

    router = LLMRouter(registry=registry)
    assert isinstance(router, LLMProvider)

    candidates = router.resolve_candidates(LLMRequest(prompt="Hi", task_type="chatbot_rag"))
    assert candidates == ["ollama"]

    response = router.generate(LLMRequest(prompt="Hi", task_type="chatbot_rag"))
    assert response.provider == "ollama"
    assert response.text == "Local answer"


def test_router_fallback_on_transient_error_and_unreachable_ollama():
    registry = ProviderRegistry()
    gemini_stub = _make_stub_provider(
        "gemini",
        side_effect=AIProviderError("Gemini rate limited (429)"),
    )
    groq_stub = _make_stub_provider("groq", response_text="Groq fallback success")
    ollama_stub = _make_stub_provider("ollama", is_local=True, response_text="Local")

    registry.register_instance("gemini", gemini_stub)
    registry.register_instance("groq", groq_stub)
    registry.register_instance("ollama", ollama_stub)

    router = LLMRouter(
        registry=registry,
        task_routes={"chatbot_rag": ["gemini", "groq", "ollama"]},
    )

    resp = router.generate(LLMRequest(prompt="Explain JOIN", task_type="chatbot_rag"))
    assert resp.provider == "groq"
    assert resp.text == "Groq fallback success"
    gemini_stub.generate.assert_called_once()
    groq_stub.generate.assert_called_once()
    ollama_stub.generate.assert_not_called()


def test_router_never_falls_back_on_auth_config_validation_or_empty_input():
    registry = ProviderRegistry()
    secondary_stub = _make_stub_provider("openai", response_text="Should not run")
    registry.register_instance("openai", secondary_stub)

    # 1. Empty prompt -> ValueError, no provider invoked
    primary_stub = _make_stub_provider("gemini", response_text="Should not run")
    registry.register_instance("gemini", primary_stub)
    router = LLMRouter(
        registry=registry,
        task_routes={"general": ["gemini", "openai"]},
    )
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        router.generate(LLMRequest(prompt="   "))
    primary_stub.generate.assert_not_called()
    secondary_stub.generate.assert_not_called()

    # 2. Auth error (401/403) -> AIProviderAuthError, NO fallback
    registry.register_instance(
        "gemini",
        _make_stub_provider("gemini", side_effect=AIProviderAuthError("401 unauthorized")),
    )
    with pytest.raises(AIProviderAuthError):
        router.generate(LLMRequest(prompt="Hello"))
    secondary_stub.generate.assert_not_called()

    # 3. ConfigurationError -> NO fallback
    registry.register_instance(
        "gemini",
        _make_stub_provider("gemini", side_effect=ConfigurationError("bad model")),
    )
    with pytest.raises(ConfigurationError):
        router.generate(LLMRequest(prompt="Hello"))
    secondary_stub.generate.assert_not_called()

    # 4. AIResponseError -> NO fallback
    registry.register_instance(
        "gemini",
        _make_stub_provider("gemini", side_effect=AIResponseError("empty response")),
    )
    with pytest.raises(AIResponseError):
        router.generate(LLMRequest(prompt="Hello"))
    secondary_stub.generate.assert_not_called()


def test_router_all_providers_fail_raises_summarized_ai_provider_error():
    registry = ProviderRegistry()
    registry.register_instance(
        "gemini",
        _make_stub_provider("gemini", side_effect=AIProviderError("503")),
    )
    registry.register_instance(
        "ollama",
        _make_stub_provider("ollama", is_local=True, side_effect=AIProviderError("unreachable")),
    )

    router = LLMRouter(
        registry=registry,
        task_routes={"exam_analysis": ["gemini", "ollama"]},
    )

    with pytest.raises(AIProviderError, match="gemini.*ollama"):
        router.generate(LLMRequest(prompt="Evaluate", task_type="exam_analysis"))


def test_router_no_candidates_raises_configuration_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_ENABLED", raising=False)

    router = LLMRouter(registry=ProviderRegistry())
    assert router.resolve_candidates(LLMRequest(prompt="Hello", task_type="code_review")) == []
    with pytest.raises(ConfigurationError, match="No configured LLM provider"):
        router.generate(LLMRequest(prompt="Hello", task_type="code_review"))


def test_router_skips_ollama_when_disabled_by_default(monkeypatch):
    monkeypatch.delenv("OLLAMA_ENABLED", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticRouterSkipKey12345678")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    registry = ProviderRegistry()
    gemini_stub = _make_stub_provider("gemini", side_effect=AIProviderError("503 unavailable"))
    registry.register_instance("gemini", gemini_stub)

    router = LLMRouter(registry=registry)
    candidates = router.resolve_candidates(LLMRequest(prompt="Hi", task_type="chatbot_rag"))
    assert "ollama" not in candidates
    assert candidates == ["gemini"]

    with pytest.raises(AIProviderError, match="gemini"):
        router.generate(LLMRequest(prompt="Hi", task_type="chatbot_rag"))


def test_router_json_mode_filters_non_json_capable_providers():
    registry = ProviderRegistry()
    no_json = _make_stub_provider("plain", supports_json_mode=False, response_text="plain")
    with_json = _make_stub_provider("gemini", supports_json_mode=True, response_text='{"a": 1}')

    registry.register(
        ProviderSpec(
            name="plain",
            capabilities=ProviderCapabilities(supports_json_mode=False),
            is_configured=lambda: True,
            factory=lambda: no_json,
        )
    )
    registry.register_instance("gemini", with_json)

    router = LLMRouter(
        registry=registry,
        task_routes={"exam_analysis": ["plain", "gemini"]},
    )

    resp = router.generate(
        LLMRequest(prompt="JSON", task_type="exam_analysis", json_mode=True)
    )
    assert resp.provider == "gemini"
    no_json.generate.assert_not_called()


def test_router_fallback_on_response_error_when_enabled_and_preserves_context():
    registry = ProviderRegistry()
    bad_primary = _make_stub_provider(
        "gemini",
        side_effect=AIResponseError("empty JSON payload"),
    )
    good_secondary = _make_stub_provider("openai", response_text='{"ok": true}')

    registry.register_instance("gemini", bad_primary)
    registry.register_instance("openai", good_secondary)

    router = LLMRouter(
        registry=registry,
        task_routes={"exam_analysis": ["gemini", "openai"]},
    )

    resp = router.generate(
        LLMRequest(
            prompt="Grade",
            task_type="exam_analysis",
            json_mode=True,
            fallback_on_response_error=True,
        )
    )
    assert resp.provider == "openai"
    assert resp.text == '{"ok": true}'

    # When all providers fail with AIResponseError, original error context is preserved
    registry.register_instance(
        "openai",
        _make_stub_provider("openai", side_effect=AIResponseError("malformed JSON")),
    )
    with pytest.raises(AIResponseError, match="empty JSON payload.*malformed JSON"):
        router.generate(
            LLMRequest(
                prompt="Grade",
                task_type="exam_analysis",
                json_mode=True,
                fallback_on_response_error=True,
            )
        )

    # Mixed AIProviderError + AIResponseError preserves both causes
    registry.register_instance(
        "gemini",
        _make_stub_provider("gemini", side_effect=AIProviderError("503 upstream")),
    )
    with pytest.raises(AIProviderError, match="503 upstream.*malformed JSON"):
        router.generate(
            LLMRequest(
                prompt="Grade",
                task_type="exam_analysis",
                json_mode=True,
                fallback_on_response_error=True,
            )
        )
