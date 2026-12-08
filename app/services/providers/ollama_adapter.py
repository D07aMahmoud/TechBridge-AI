import os
from typing import Any

import requests

from app.core import config as app_config
from app.core.config import (
    DEFAULT_OLLAMA_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_OLLAMA_READ_TIMEOUT_SECONDS,
    get_ollama_base_url,
    get_provider_model,
    get_provider_timeout,
    is_ollama_enabled,
)
from app.core.exceptions import (
    AIProviderAuthError,
    AIProviderError,
    AIResponseError,
    ConfigurationError,
)
from app.core.logging import get_logger
from app.services.llm_provider import (
    LLMRequest,
    LLMResponse,
    ProviderCapabilities,
    build_usage_metadata,
    wrap_provider_exception,
)

logger = get_logger(__name__)


class OllamaAdapter:
    """Local LLMProvider adapter communicating with Ollama's HTTP API."""

    name = "ollama"
    capabilities = ProviderCapabilities(
        supports_json_mode=True,
        supports_system_prompt=True,
        is_local=True,
    )

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        connect_timeout: float = DEFAULT_OLLAMA_CONNECT_TIMEOUT_SECONDS,
        read_timeout: float = DEFAULT_OLLAMA_READ_TIMEOUT_SECONDS,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self.model = self._resolve_model_for_init()

    def _resolve_model_for_init(self) -> str:
        if self._model is not None:
            return self._model.strip()
        if app_config.OLLAMA_MODEL != app_config._IMPORTED_OLLAMA_MODEL:
            raw_model = app_config.OLLAMA_MODEL
        else:
            raw_model = os.getenv("OLLAMA_MODEL", app_config.DEFAULT_OLLAMA_MODEL)
        return raw_model.strip() if isinstance(raw_model, str) else ""

    def _resolve_model_for_call(self, request_model: str | None) -> str:
        if request_model is not None:
            model_name = request_model.strip()
            if not model_name:
                raise ConfigurationError("OLLAMA_MODEL is missing.")
            return model_name
        if self._model is not None:
            model_name = self._model.strip()
            if not model_name:
                raise ConfigurationError("OLLAMA_MODEL is missing.")
            return model_name
        return get_provider_model("ollama")

    def _resolve_base_url(self) -> str:
        if self._base_url is not None:
            cleaned = self._base_url.strip().rstrip("/")
            if not cleaned or not cleaned.startswith(("http://", "https://")):
                raise ConfigurationError(
                    "OLLAMA_BASE_URL must start with http:// or https://."
                )
            return cleaned
        return get_ollama_base_url()

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a normalized response from a local Ollama server."""
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not is_ollama_enabled():
            raise ConfigurationError(
                "Ollama provider is disabled. Set OLLAMA_ENABLED=true and ensure a local "
                "Ollama server is running at OLLAMA_BASE_URL to enable it."
            )

        base_url = self._resolve_base_url()
        model_name = self._resolve_model_for_call(request.model)

        payload: dict[str, Any] = {
            "model": model_name,
            "prompt": request.prompt,
            "stream": False,
        }
        if request.json_mode:
            payload["format"] = "json"
        if request.temperature is not None:
            payload["options"] = {"temperature": request.temperature}

        explicit_read_timeout = get_provider_timeout("ollama", explicit_only=True)
        read_timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else (explicit_read_timeout if explicit_read_timeout is not None else self._read_timeout)
        )

        try:
            response = requests.post(
                f"{base_url}/api/generate",
                json=payload,
                timeout=(self._connect_timeout, read_timeout),
            )
            status_code = getattr(response, "status_code", 200)
            if status_code in (401, 403):
                raise AIProviderAuthError(
                    f"Ollama authentication/authorization failed (HTTP {status_code}).",
                    status_code=status_code,
                    retryable=False,
                )
            if status_code in (400, 404, 422):
                raise AIProviderError(
                    f"Ollama model '{model_name}' or request unavailable/invalid (HTTP {status_code}).",
                    status_code=status_code,
                    retryable=False,
                )
            if status_code >= 400:
                raise AIProviderError(
                    f"Ollama provider request failed (HTTP {status_code}).",
                    status_code=status_code,
                    retryable=status_code in (408, 429) or status_code >= 500,
                )
            data = response.json()
        except (ConfigurationError, AIProviderError, AIResponseError):
            raise
        except ValueError as exc:
            raise AIResponseError("Ollama returned malformed JSON payload.") from exc
        except Exception as exc:
            raise wrap_provider_exception(
                "Ollama",
                "provider request failed",
                exc,
                logger,
            ) from None

        if not isinstance(data, dict):
            raise AIResponseError("Ollama returned an empty or invalid response.")

        text = data.get("response")
        if not isinstance(text, str) or not text.strip():
            raise AIResponseError("Ollama returned an empty or invalid response.")

        metadata = build_usage_metadata(
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
        )

        return LLMResponse(
            text=text,
            provider=self.name,
            model=model_name,
            metadata=metadata,
        )

    def generate_response(self, prompt: str) -> str:
        """Generate a text response from Ollama for a non-empty prompt."""
        return self.generate(LLMRequest(prompt=prompt)).text
