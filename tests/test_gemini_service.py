import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.core import config as app_config
from app.core.exceptions import AIResponseError, ConfigurationError
from app.services import gemini_adapter as adapter_module
from app.services.gemini_service import GeminiService, gemini_service
from app.services.llm_provider import LLMRequest, LLMResponse
from app.services.llm_router import LLMRouter
from app.services.provider_registry import ProviderRegistry


@pytest.fixture(autouse=True)
def block_live_genai_client(monkeypatch):
    """Ensure zero live google.genai.Client calls can occur in offline tests."""

    def _forbid_live_client(*args, **kwargs):
        raise AssertionError("Live genai.Client must not be called in offline tests.")

    monkeypatch.setattr(adapter_module.genai, "Client", _forbid_live_client)


class FakeLLMProvider:
    def __init__(self, response: str = "Fake provider response") -> None:
        self.response = response
        self.prompts: list[str] = []

    def generate_response(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response


def test_gemini_service_with_injected_fake_provider():
    fake_provider = FakeLLMProvider("Injected provider answer")
    service = GeminiService(provider=fake_provider)

    result = service.generate_response("What is Python?")

    assert result == "Injected provider answer"
    assert fake_provider.prompts == ["What is Python?"]


def test_gemini_service_instantiation_without_api_key_is_lazy(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client_factory = MagicMock()
    monkeypatch.setattr(adapter_module.genai, "Client", client_factory)

    service = GeminiService()

    client_factory.assert_not_called()
    with pytest.raises(ConfigurationError):
        service.generate_response("Hello")


def test_gemini_service_delegates_to_gemini_adapter_lazily(monkeypatch):
    synthetic_key = "AIzaSySyntheticFacadeTestKey12345678"
    monkeypatch.setenv("GEMINI_API_KEY", synthetic_key)

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Adapter reply"
    )
    client_factory = MagicMock(return_value=mock_client)
    monkeypatch.setattr(adapter_module.genai, "Client", client_factory)

    service = GeminiService()
    client_factory.assert_not_called()

    result = service.generate_response("Explain OOP.")

    assert result == "Adapter reply"
    client_factory.assert_called_once_with(api_key=synthetic_key)


def test_gemini_service_monkeypatching_remains_compatible(monkeypatch):
    monkeypatch.setattr(
        gemini_service,
        "generate_response",
        lambda prompt: f"Mocked: {prompt}",
    )

    assert gemini_service.generate_response("SQL") == "Mocked: SQL"


def test_import_gemini_and_embedding_services_without_api_key_or_client():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(app_config.BASE_DIR)
    env.pop("GEMINI_API_KEY", None)

    script = (
        "import dotenv\n"
        "from google import genai\n"
        "dotenv.load_dotenv = lambda *args, **kwargs: False\n"
        "client_calls = []\n"
        "genai.Client = lambda *args, **kwargs: client_calls.append((args, kwargs))\n"
        "from app.services.gemini_service import GeminiService, gemini_service\n"
        "from app.services.embedding_service import EmbeddingService, embedding_service\n"
        "assert client_calls == []\n"
        "g = GeminiService()\n"
        "e = EmbeddingService()\n"
        "assert gemini_service is not None\n"
        "assert embedding_service is not None\n"
        "assert client_calls == []\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_gemini_service_generate_for_task_uses_router_and_preserves_json_mode():
    registry = ProviderRegistry()
    stub = MagicMock()
    stub.name = "openai"
    stub.model = "gpt-4o-mini"
    stub.generate.return_value = LLMResponse(
        text='{"result": "Correct"}',
        provider="openai",
        model="gpt-4o-mini",
    )
    registry.register_instance("openai", stub)

    router = LLMRouter(registry=registry, task_routes={"exam_analysis": ["openai"]})
    service = GeminiService(router=router)

    result = service.generate_for_task(
        "Evaluate SQL",
        task_type="exam_analysis",
        json_mode=True,
    )
    assert result == '{"result": "Correct"}'
    stub.generate.assert_called_once_with(
        LLMRequest(prompt="Evaluate SQL", task_type="exam_analysis", json_mode=True)
    )


def test_domain_services_raise_ai_response_error_with_value_error_compat(monkeypatch):
    from app.services.code_review_service import code_review_service
    from app.services.performance_analysis_service import performance_analysis_service
    from app.services.recommendation_service import recommendation_service

    monkeypatch.setattr(gemini_service, "generate_response", lambda prompt: "   ")

    with pytest.raises(AIResponseError) as code_exc:
        code_review_service.review_code("print(1)")
    assert isinstance(code_exc.value, ValueError)

    with pytest.raises(AIResponseError) as rec_exc:
        recommendation_service.generate_recommendations({"answer_score": 50})
    assert isinstance(rec_exc.value, ValueError)

    with pytest.raises(AIResponseError) as perf_exc:
        performance_analysis_service.analyze_performance(
            {
                "student_id": "STU001",
                "grades": [{"subject": "SQL", "score": 80, "max_score": 100}],
            }
        )
    assert isinstance(perf_exc.value, ValueError)

    # Markdown fence compatibility safety net still works when JSON mode returns fenced output
    monkeypatch.setattr(
        gemini_service,
        "generate_response",
        lambda prompt: (
            '```json\n'
            '{"student_id":"STU001","overall_performance":"Good","average_score":80.0,'
            '"strengths":["SQL"],"weaknesses":[],"recurring_issues":[],"progress":"Unknown",'
            '"recommendations":["Keep going"],"summary":"Good"}\n'
            '```'
        ),
    )
    parsed = performance_analysis_service.analyze_performance(
        {
            "student_id": "STU001",
            "grades": [{"subject": "SQL", "score": 80, "max_score": 100}],
        }
    )
    assert parsed["status"] == "success"

