import importlib
import os
from typing import Any, Callable

from app.core import config as app_config
from app.core.config import (
    get_provider_base_url,
    get_provider_model,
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


class OpenAICompatibleAdapter:
    """Shared lazy adapter base for OpenAI-compatible SDKs (OpenAI, Groq)."""

    name: str = ""
    _display_name: str = ""
    _sdk_module_name: str = ""
    _client_class_name: str = ""
    _api_key_env_name: str = ""
    _model_env_name: str = ""
    _default_model: str = ""
    _module_attr_name: str = ""
    _imported_attr_name: str = ""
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
        self._logger = get_logger(f"{__name__}.{self.name}")
        self.model = self._resolve_model_for_init()

    def _get_api_key(self) -> str:
        raise NotImplementedError

    def _resolve_model_for_init(self) -> str:
        if self._model is not None:
            return self._model.strip()

        current_val = getattr(app_config, self._module_attr_name, None)
        imported_val = getattr(app_config, self._imported_attr_name, None)
        if current_val != imported_val:
            raw_model = current_val
        else:
            raw_model = os.getenv(self._model_env_name, self._default_model)
        return raw_model.strip() if isinstance(raw_model, str) else ""

    def _resolve_model_for_call(self, request_model: str | None) -> str:
        if request_model is not None:
            model_name = request_model.strip()
            if not model_name:
                raise ConfigurationError(f"{self._model_env_name} is missing.")
            return model_name
        if self._model is not None:
            model_name = self._model.strip()
            if not model_name:
                raise ConfigurationError(f"{self._model_env_name} is missing.")
            return model_name
        return get_provider_model(self.name)

    def _get_client(self) -> Any:
        """Lazily import the optional SDK and initialize its client."""
        if self._client is not None:
            return self._client

        if not is_provider_enabled(self.name):
            raise ConfigurationError(
                f"{self._display_name} provider is disabled via configuration."
            )

        api_key = self._get_api_key()
        base_url = get_provider_base_url(self.name)
        try:
            sdk_module = importlib.import_module(self._sdk_module_name)
        except ImportError:
            self._logger.error(
                "%s optional SDK '%s' is not installed.",
                self._display_name,
                self._sdk_module_name,
            )
            raise AIProviderError(
                f"{self._display_name} optional SDK '{self._sdk_module_name}' is not installed. "
                f"Install '{self._sdk_module_name}' and set {self._api_key_env_name} to enable {self._display_name}."
            ) from None

        client_kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url is not None:
            client_kwargs["base_url"] = base_url

        try:
            client_cls: Callable[..., Any] = getattr(sdk_module, self._client_class_name)
            self._client = client_cls(**client_kwargs)
        except ConfigurationError:
            raise
        except Exception as exc:
            raise wrap_provider_exception(
                self._display_name,
                "client initialization failed",
                exc,
                self._logger,
            ) from None

        return self._client

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a normalized response using chat completions."""
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not is_provider_enabled(self.name):
            raise ConfigurationError(
                f"{self._display_name} provider is disabled via configuration."
            )

        model_name = self._resolve_model_for_call(request.model)
        client = self._get_client()

        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        effective_timeout = (
            request.timeout_seconds
            if request.timeout_seconds is not None
            else get_provider_timeout(self.name, explicit_only=True)
        )
        if effective_timeout is not None:
            kwargs["timeout"] = effective_timeout

        try:
            response = client.chat.completions.create(**kwargs)
        except (ConfigurationError, AIProviderError, AIResponseError):
            raise
        except Exception as exc:
            raise wrap_provider_exception(
                self._display_name,
                "provider request failed",
                exc,
                self._logger,
            ) from None

        choices = getattr(response, "choices", None) if response is not None else None
        if not choices:
            raise AIResponseError(
                f"{self._display_name} returned an empty or invalid response."
            )

        message = getattr(choices[0], "message", None)
        text = getattr(message, "content", None) if message is not None else None
        if not isinstance(text, str) or not text.strip():
            raise AIResponseError(
                f"{self._display_name} returned an empty or invalid response."
            )

        usage = getattr(response, "usage", None)
        metadata = (
            build_usage_metadata(
                input_tokens=getattr(usage, "prompt_tokens", None),
                output_tokens=getattr(usage, "completion_tokens", None),
                total_tokens=getattr(usage, "total_tokens", None),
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
        """Generate a text response for a non-empty prompt."""
        return self.generate(LLMRequest(prompt=prompt)).text
