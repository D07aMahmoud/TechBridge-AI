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
    assert router.last_routing_status["outcome"] == "all_fallbacks_exhausted"


def test_router_bounded_retries_multi_hop_fallback_and_task_specific_routes():
    registry = ProviderRegistry()

    # 1. Transient retry succeeds on 2nd attempt without hitting secondary
    flaky_primary = _make_stub_provider(
        "gemini",
        side_effect=[
            AIProviderError("Gemini timeout (504)"),
            LLMResponse(text="Recovered primary", provider="gemini", model="gemini-2.5-flash"),
        ],
    )
    secondary = _make_stub_provider("groq", response_text="Groq secondary")
    registry.register_instance("gemini", flaky_primary)
    registry.register_instance("groq", secondary)

    retry_router = LLMRouter(
        registry=registry,
        task_routes={"chatbot_rag": ["gemini", "groq"]},
        max_transient_retries=1,
    )
    recovered = retry_router.generate(LLMRequest(prompt="Retry test", task_type="chatbot_rag"))
    assert recovered.provider == "gemini"
    assert recovered.metadata["fallback_used"] is False
    assert recovered.metadata["attempt_count_for_winner"] == 2
    assert recovered.metadata["routing_outcome"] == "primary_success"
    secondary.generate.assert_not_called()

    # 2. Permanent non-retryable missing-SDK error skips extra retries immediately
    missing_sdk_stub = _make_stub_provider(
        "openai",
        side_effect=AIProviderError("OpenAI optional SDK 'openai' is not installed."),
    )
    ollama_stub = _make_stub_provider("ollama", is_local=True, response_text="Ollama final")
    registry.register_instance(
        "gemini",
        _make_stub_provider("gemini", side_effect=AIProviderError("Rate limit 429")),
    )
    registry.register_instance(
        "groq",
        _make_stub_provider("groq", side_effect=AIResponseError("Malformed JSON")),
    )
    registry.register_instance("openai", missing_sdk_stub)
    registry.register_instance("ollama", ollama_stub)

    multi_router = LLMRouter(registry=registry, max_transient_retries=1)
    # Task-specific ordering differs: chatbot_rag puts groq before openai; exam_analysis puts openai before groq
    assert multi_router.resolve_candidates(
        LLMRequest(prompt="Q", task_type="chatbot_rag")
    ) == ["gemini", "groq", "openai", "ollama"]
    assert multi_router.resolve_candidates(
        LLMRequest(prompt="Q", task_type="exam_analysis")
    ) == ["gemini", "openai", "groq", "ollama"]

    resp = multi_router.generate(
        LLMRequest(
            prompt="Run 4-provider chain",
            task_type="chatbot_rag",
            fallback_on_response_error=True,
        )
    )
    assert resp.provider == "ollama"
    assert resp.model == "ollama-model"
    assert resp.metadata["fallback_used"] is True
    assert resp.metadata["routing_outcome"] == "fallback_success"
    assert resp.metadata["attempted_providers"] == ["gemini", "groq", "openai", "ollama"]
    assert len(resp.metadata["failed_attempts"]) == 3
    # Non-retryable SDK missing error called once despite max_transient_retries=1
    missing_sdk_stub.generate.assert_called_once()
    assert retry_router.last_routing_status["outcome"] == "primary_success"


def test_router_missing_model_404_skips_retries_and_disabled_provider_skipped(monkeypatch):
    import logging
    from app.services.llm_provider import wrap_provider_exception

    # 1. Wrap a 404 model-not-found error -> non-retryable, zero wasted retries, falls back to secondary
    class ModelNotFoundError(Exception):
        code = 404

    wrapped_404 = wrap_provider_exception(
        "Gemini",
        "provider request failed",
        ModelNotFoundError("models/gemini-3.8-flash is not found"),
        logging.getLogger("test_router_404"),
    )
    assert wrapped_404.status_code == 404
    assert wrapped_404.retryable is False

    # Wrap a 503 ServerError -> retryable=True
    class ServerError(Exception):
        code = 503

    wrapped_503 = wrap_provider_exception(
        "Gemini",
        "provider request failed",
        ServerError("503 UNAVAILABLE"),
        logging.getLogger("test_router_503"),
    )
    assert wrapped_503.status_code == 503
    assert wrapped_503.retryable is True

    registry = ProviderRegistry()
    primary_404 = _make_stub_provider("gemini", side_effect=wrapped_404)
    secondary_ok = _make_stub_provider("ollama", is_local=True, response_text="Ollama rescued")
    registry.register_instance("gemini", primary_404)
    registry.register_instance("ollama", secondary_ok)

    router = LLMRouter(
        registry=registry,
        task_routes={"exam_analysis": ["gemini", "ollama"]},
        max_transient_retries=2,
    )
    res = router.generate(LLMRequest(prompt="Evaluate", task_type="exam_analysis"))
    assert res.provider == "ollama"
    assert res.metadata["fallback_used"] is True
    # Must NOT waste retries on 404 missing model
    primary_404.generate.assert_called_once()

    # 2. ServerError retries up to bounded max_transient_retries, then falls back cleanly
    primary_503 = _make_stub_provider("gemini", side_effect=wrapped_503)
    registry.register_instance("gemini", primary_503)
    res_503 = router.generate(LLMRequest(prompt="Evaluate", task_type="exam_analysis"))
    assert res_503.provider == "ollama"
    assert primary_503.generate.call_count == 3  # 1 initial + 2 transient retries

    # 3. GEMINI_ENABLED=false skips gemini during resolve_candidates without calling it
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticDisabledGeminiKey1234")
    monkeypatch.setenv("GEMINI_ENABLED", "false")
    monkeypatch.setenv("OLLAMA_ENABLED", "true")
    env_registry = ProviderRegistry()
    assert env_registry.is_available("gemini") is False
    assert env_registry.is_available("ollama") is True
    env_router = LLMRouter(registry=env_registry)
    assert env_router.resolve_candidates(LLMRequest(prompt="Hi", task_type="general")) == ["ollama"]
