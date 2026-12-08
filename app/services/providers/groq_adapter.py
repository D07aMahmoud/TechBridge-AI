from app.core.config import DEFAULT_GROQ_MODEL, get_groq_api_key
from app.services.providers._openai_compatible import OpenAICompatibleAdapter


class GroqAdapter(OpenAICompatibleAdapter):
    """Optional lazy LLMProvider adapter backed by the official Groq SDK."""

    name = "groq"
    _display_name = "Groq"
    _sdk_module_name = "groq"
    _client_class_name = "Groq"
    _api_key_env_name = "GROQ_API_KEY"
    _model_env_name = "GROQ_MODEL"
    _default_model = DEFAULT_GROQ_MODEL
    _module_attr_name = "GROQ_MODEL"
    _imported_attr_name = "_IMPORTED_GROQ_MODEL"

    def _get_api_key(self) -> str:
        return get_groq_api_key()
