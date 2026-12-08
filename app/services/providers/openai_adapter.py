from app.core.config import DEFAULT_OPENAI_MODEL, get_openai_api_key
from app.services.providers._openai_compatible import OpenAICompatibleAdapter


class OpenAIAdapter(OpenAICompatibleAdapter):
    """Optional lazy LLMProvider adapter backed by the official OpenAI SDK."""

    name = "openai"
    _display_name = "OpenAI"
    _sdk_module_name = "openai"
    _client_class_name = "OpenAI"
    _api_key_env_name = "OPENAI_API_KEY"
    _model_env_name = "OPENAI_MODEL"
    _default_model = DEFAULT_OPENAI_MODEL
    _module_attr_name = "OPENAI_MODEL"
    _imported_attr_name = "_IMPORTED_OPENAI_MODEL"

    def _get_api_key(self) -> str:
        return get_openai_api_key()
