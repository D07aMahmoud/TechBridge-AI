import os
from typing import Any

from google import genai

from app.core import config as app_config
from app.core.config import (
    get_gemini_api_key,
    get_provider_base_url,
    get_provider_timeout,
    is_provider_enabled,
)
from app.core.exceptions import (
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


class GeminiAdapter:
    """LLMProvider adapter backed by the Google GenAI SDK."""

    name = "gemini"
    capabilities = ProviderCapabilities(
        supports_json_mode=True,
        supports_system_prompt=True,
        is_local=False,
    )

    def __init__(
        self,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._model = model
        self._client = client
        self.model = self._resolve_model()

    def _resolve_model(self) -> str:
        """Resolve the configured Gemini model name without failing at init time."""
        if self._model is not None:
            return self._model.strip()

        if app_config.GEMINI_MODEL != app_config._IMPORTED_GEMINI_MODEL:
            raw_model = app_config.GEMINI_MODEL
        else:
            raw_model = os.getenv("GEMINI_MODEL", app_config.DEFAULT_GEMINI_MODEL)

        return raw_model.strip() if isinstance(raw_model, str) else ""

    def _get_client(self) -> Any:
        """Lazily initialize and return the Gemini SDK client."""
        if self._client is not None:
            return self._client

        if not is_provider_enabled("gemini"):
            raise ConfigurationError(
                "Gemini provider is disabled via GEMINI_ENABLED=false."
            )

        api_key = get_gemini_api_key()
        base_url = get_provider_base_url("gemini")
        explicit_timeout = get_provider_timeout("gemini", explicit_only=True)
        client_kwargs: dict[str, Any] = {"api_key": api_key}
        http_options: dict[str, Any] = {}
        if base_url is not None:
            http_options["base_url"] = base_url
        if explicit_timeout is not None:
            http_options["timeout"] = int(explicit_timeout * 1000)
        if http_options:
            client_kwargs["http_options"] = http_options

        try:
            self._client = genai.Client(**client_kwargs)
        except ConfigurationError:
            raise
        except Exception as exc:
            raise wrap_provider_exception(
                "Gemini",
                "client initialization failed",
                exc,
                logger,
            ) from None

        return self._client

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a normalized response from Gemini for a structured LLMRequest."""
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not is_provider_enabled("gemini"):
            raise ConfigurationError(
                "Gemini provider is disabled via GEMINI_ENABLED=false."
            )

        raw_model = request.model if request.model is not None else self.model
        model_name = raw_model.strip() if isinstance(raw_model, str) else ""
        if not model_name:
            raise ConfigurationError("GEMINI_MODEL is missing.")

        client = self._get_client()

        generation_config: dict[str, object] = {}
        if request.json_mode:
            generation_config["response_mime_type"] = "application/json"
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.timeout_seconds is not None:
            generation_config["http_options"] = {"timeout": int(request.timeout_seconds * 1000)}

        try:
            if generation_config:
                response = client.models.generate_content(
                    model=model_name,
                    contents=request.prompt,
                    config=generation_config,
                )
            else:
                response = client.models.generate_content(
                    model=model_name,
                    contents=request.prompt,
                )
        except (ConfigurationError, AIProviderError, AIResponseError):
            raise
        except Exception as exc:
            raise wrap_provider_exception(
                "Gemini",
                "provider request failed",
                exc,
                logger,
            ) from None

        text = getattr(response, "text", None) if response is not None else None
        if not isinstance(text, str) or not text.strip():
            raise AIResponseError("Gemini returned an empty or invalid response.")

        usage = getattr(response, "usage_metadata", None)
        metadata = (
            build_usage_metadata(
                input_tokens=getattr(usage, "prompt_token_count", None),
                output_tokens=getattr(usage, "candidates_token_count", None),
                total_tokens=getattr(usage, "total_token_count", None),
            )
            if usage is not None
            else {}
        )

        return LLMResponse(
            text=text,
            provider=self.name,
            model=model_name,
            metadata=metadata,
        )

    def generate_response(self, prompt: str) -> str:
        """Generate a text response from Gemini for a non-empty prompt."""
        return self.generate(LLMRequest(prompt=prompt)).text

