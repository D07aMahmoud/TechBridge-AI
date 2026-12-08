import importlib.util
import json
import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from app.core.exceptions import ConfigurationError
from app.core.logging import redact_secrets

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Environment file
ENV_FILE = BASE_DIR / ".env"

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_OLLAMA_MODEL = "llama3.1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_CONNECT_TIMEOUT_SECONDS = 1.5
DEFAULT_OLLAMA_READ_TIMEOUT_SECONDS = 30.0
DEFAULT_CLOUD_TIMEOUT_SECONDS = 30.0
DEFAULT_LLM_TRANSIENT_RETRIES = 0
MAX_LLM_TRANSIENT_RETRIES = 2

_COMMON_PLACEHOLDER_KEYS = frozenset({
    "your-gemini-api-key-here",
    "your_gemini_api_key_here",
    "your-openai-api-key-here",
    "your_openai_api_key_here",
    "your-groq-api-key-here",
    "your_groq_api_key_here",
    "your-api-key-here",
    "your_api_key_here",
    "replace-with-your-api-key",
    "changeme",
})
_PLACEHOLDER_API_KEYS = _COMMON_PLACEHOLDER_KEYS


def _clean_env_value(value: str | None) -> str | None:
    """Strip surrounding whitespace from string configuration values."""
    if value is None:
        return None
    return value.strip()


def load_env(
    env_file: Path = ENV_FILE,
    override: bool = False,
) -> bool:
    """Load environment variables from env_file without overriding existing vars by default."""
    return load_dotenv(dotenv_path=env_file, override=override)


# Load environment variables (process env takes precedence over .env)
load_env(env_file=ENV_FILE, override=False)

# API Configuration
GEMINI_API_KEY = _clean_env_value(os.getenv("GEMINI_API_KEY"))
OPENAI_API_KEY = _clean_env_value(os.getenv("OPENAI_API_KEY"))
GROQ_API_KEY = _clean_env_value(os.getenv("GROQ_API_KEY"))

_raw_model = _clean_env_value(os.getenv("GEMINI_MODEL"))
GEMINI_MODEL = DEFAULT_GEMINI_MODEL if _raw_model is None else _raw_model

_raw_openai_model = _clean_env_value(os.getenv("OPENAI_MODEL"))
OPENAI_MODEL = (
    DEFAULT_OPENAI_MODEL if _raw_openai_model is None else _raw_openai_model
)

_raw_groq_model = _clean_env_value(os.getenv("GROQ_MODEL"))
GROQ_MODEL = DEFAULT_GROQ_MODEL if _raw_groq_model is None else _raw_groq_model

_raw_ollama_model = _clean_env_value(os.getenv("OLLAMA_MODEL"))
OLLAMA_MODEL = (
    DEFAULT_OLLAMA_MODEL if _raw_ollama_model is None else _raw_ollama_model
)

_raw_ollama_url = _clean_env_value(os.getenv("OLLAMA_BASE_URL"))
OLLAMA_BASE_URL = (
    DEFAULT_OLLAMA_BASE_URL
    if _raw_ollama_url is None
    else _raw_ollama_url.rstrip("/")
)

# Database Configuration
_raw_chroma_path = _clean_env_value(os.getenv("CHROMA_DB_PATH"))
CHROMA_DB_PATH = _raw_chroma_path or str(BASE_DIR / "chroma_db")

_IMPORTED_GEMINI_API_KEY = GEMINI_API_KEY
_IMPORTED_OPENAI_API_KEY = OPENAI_API_KEY
_IMPORTED_GROQ_API_KEY = GROQ_API_KEY
_IMPORTED_GEMINI_MODEL = GEMINI_MODEL
_IMPORTED_OPENAI_MODEL = OPENAI_MODEL
_IMPORTED_GROQ_MODEL = GROQ_MODEL
_IMPORTED_OLLAMA_MODEL = OLLAMA_MODEL
_IMPORTED_OLLAMA_BASE_URL = OLLAMA_BASE_URL
_IMPORTED_CHROMA_DB_PATH = CHROMA_DB_PATH


def _resolve_env_or_module(
    env_name: str,
    current_value: str | None,
    imported_value: str | None,
    default: str | None = None,
) -> str | None:
    if current_value != imported_value:
        return current_value
    raw = os.getenv(env_name)
    if raw is None:
        return default
    return _clean_env_value(raw)


def _resolve_raw_api_key() -> str | None:
    if GEMINI_API_KEY != _IMPORTED_GEMINI_API_KEY:
        return GEMINI_API_KEY
    return os.getenv("GEMINI_API_KEY")


def _resolve_raw_model() -> str | None:
    return _resolve_env_or_module(
        "GEMINI_MODEL",
        GEMINI_MODEL,
        _IMPORTED_GEMINI_MODEL,
        DEFAULT_GEMINI_MODEL,
    )


def _resolve_chroma_db_path() -> str:
    raw_path = _resolve_env_or_module(
        "CHROMA_DB_PATH",
        CHROMA_DB_PATH,
        _IMPORTED_CHROMA_DB_PATH,
        _IMPORTED_CHROMA_DB_PATH,
    )
    cleaned_path = _clean_env_value(raw_path) if isinstance(raw_path, str) else None
    return cleaned_path or str(BASE_DIR / "chroma_db")


def _validate_api_key_value(
    env_name: str,
    raw_key: str | None,
) -> str:
    if raw_key is None:
        raise ConfigurationError(
            f"{env_name} is missing. Set {env_name} in your environment or .env file."
        )

    cleaned_key = _clean_env_value(raw_key)
    if not cleaned_key:
        raise ConfigurationError(
            f"{env_name} is empty. Check your environment or .env file."
        )

    if cleaned_key.lower() in _COMMON_PLACEHOLDER_KEYS:
        raise ConfigurationError(
            f"{env_name} is set to a placeholder value. Provide a valid key."
        )

    return cleaned_key


def get_gemini_api_key() -> str:
    """Return a validated, non-placeholder Gemini API key or raise ConfigurationError."""
    return _validate_api_key_value("GEMINI_API_KEY", _resolve_raw_api_key())


def get_openai_api_key() -> str:
    """Return a validated, non-placeholder OpenAI API key or raise ConfigurationError."""
    raw_key = (
        OPENAI_API_KEY
        if OPENAI_API_KEY != _IMPORTED_OPENAI_API_KEY
        else os.getenv("OPENAI_API_KEY")
    )
    return _validate_api_key_value("OPENAI_API_KEY", raw_key)


def get_groq_api_key() -> str:
    """Return a validated, non-placeholder Groq API key or raise ConfigurationError."""
    raw_key = (
        GROQ_API_KEY
        if GROQ_API_KEY != _IMPORTED_GROQ_API_KEY
        else os.getenv("GROQ_API_KEY")
    )
    return _validate_api_key_value("GROQ_API_KEY", raw_key)


def get_ollama_base_url() -> str:
    """Return the validated local Ollama base URL without performing network checks."""
    raw_url = _resolve_env_or_module(
        "OLLAMA_BASE_URL",
        OLLAMA_BASE_URL,
        _IMPORTED_OLLAMA_BASE_URL,
        DEFAULT_OLLAMA_BASE_URL,
    )
    cleaned_url = _clean_env_value(raw_url) if isinstance(raw_url, str) else ""
    if not cleaned_url:
        raise ConfigurationError("OLLAMA_BASE_URL is missing.")
    normalized = cleaned_url.rstrip("/")
    if not normalized.startswith(("http://", "https://")):
        raise ConfigurationError("OLLAMA_BASE_URL must start with http:// or https://.")
    return normalized


def _parse_bool_env(env_name: str, raw: str | None, *, default: bool) -> bool:
    if raw is None or raw == "":
        return default
    lowered = raw.lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"Invalid {env_name} boolean value: {raw!r}")


def is_ollama_enabled() -> bool:
    """Return whether local Ollama fallback is enabled via OLLAMA_ENABLED (default False)."""
    raw = _clean_env_value(os.getenv("OLLAMA_ENABLED"))
    return _parse_bool_env("OLLAMA_ENABLED", raw, default=False)


def is_provider_enabled(provider: str) -> bool:
    """Return whether the specified LLM provider is enabled via configuration."""
    normalized = provider.strip().lower()
    if normalized == "ollama":
        return is_ollama_enabled()
    env_map = {
        "gemini": "GEMINI_ENABLED",
        "openai": "OPENAI_ENABLED",
        "groq": "GROQ_ENABLED",
    }
    env_name = env_map.get(normalized)
    if env_name is None:
        raise ConfigurationError(f"Unsupported provider: {provider!r}")
    raw = _clean_env_value(os.getenv(env_name))
    return _parse_bool_env(env_name, raw, default=True)


def get_provider_base_url(provider: str) -> str | None:
    """Return validated base URL override for a provider, or None when unset."""
    normalized = provider.strip().lower()
    if normalized == "ollama":
        return get_ollama_base_url()
    env_map = {
        "gemini": "GEMINI_BASE_URL",
        "openai": "OPENAI_BASE_URL",
        "groq": "GROQ_BASE_URL",
    }
    env_name = env_map.get(normalized)
    if env_name is None:
        raise ConfigurationError(f"Unsupported provider: {provider!r}")
    raw = _clean_env_value(os.getenv(env_name))
    if not raw:
        return None
    cleaned = raw.rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        raise ConfigurationError(f"{env_name} must start with http:// or https://.")
    return cleaned


def get_provider_timeout(
    provider: str,
    *,
    explicit_only: bool = False,
) -> float | None:
    """Return configured positive finite request timeout (seconds) for a provider."""
    normalized = provider.strip().lower()
    env_map = {
        "gemini": "GEMINI_TIMEOUT_SECONDS",
        "openai": "OPENAI_TIMEOUT_SECONDS",
        "groq": "GROQ_TIMEOUT_SECONDS",
        "ollama": "OLLAMA_READ_TIMEOUT_SECONDS",
    }
    env_name = env_map.get(normalized)
    if env_name is None:
        raise ConfigurationError(f"Unsupported provider: {provider!r}")

    raw = _clean_env_value(os.getenv(env_name))
    selected_name = env_name
    if not raw:
        raw = _clean_env_value(os.getenv("LLM_TIMEOUT_SECONDS"))
        selected_name = "LLM_TIMEOUT_SECONDS"
    if not raw:
        if explicit_only:
            return None
        return (
            DEFAULT_OLLAMA_READ_TIMEOUT_SECONDS
            if normalized == "ollama"
            else DEFAULT_CLOUD_TIMEOUT_SECONDS
        )
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{selected_name} must be a positive number.") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ConfigurationError(f"{selected_name} must be a positive finite number.")
    return parsed


def get_llm_transient_retries() -> int:
    """Return bounded per-provider transient retry count from LLM_TRANSIENT_RETRIES."""
    raw = _clean_env_value(os.getenv("LLM_TRANSIENT_RETRIES"))
    if not raw:
        return DEFAULT_LLM_TRANSIENT_RETRIES
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ConfigurationError("LLM_TRANSIENT_RETRIES must be an integer.") from exc
    if parsed < 0:
        raise ConfigurationError("LLM_TRANSIENT_RETRIES cannot be negative.")
    return min(parsed, MAX_LLM_TRANSIENT_RETRIES)


def is_sdk_installed(module_name: str) -> bool:
    """Safely detect whether an optional SDK package or test stub is importable."""
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def get_provider_model(provider: str) -> str:
    """Return the configured model name for a provider or raise ConfigurationError."""
    normalized = provider.strip().lower()
    if normalized == "gemini":
        raw_model = _resolve_raw_model()
        env_name = "GEMINI_MODEL"
    elif normalized == "openai":
        raw_model = _resolve_env_or_module(
            "OPENAI_MODEL",
            OPENAI_MODEL,
            _IMPORTED_OPENAI_MODEL,
            DEFAULT_OPENAI_MODEL,
        )
        env_name = "OPENAI_MODEL"
    elif normalized == "groq":
        raw_model = _resolve_env_or_module(
            "GROQ_MODEL",
            GROQ_MODEL,
            _IMPORTED_GROQ_MODEL,
            DEFAULT_GROQ_MODEL,
        )
        env_name = "GROQ_MODEL"
    elif normalized == "ollama":
        raw_model = _resolve_env_or_module(
            "OLLAMA_MODEL",
            OLLAMA_MODEL,
            _IMPORTED_OLLAMA_MODEL,
            DEFAULT_OLLAMA_MODEL,
        )
        env_name = "OLLAMA_MODEL"
    else:
        raise ConfigurationError(f"Unsupported provider: {provider!r}")

    if raw_model is None or not raw_model.strip():
        raise ConfigurationError(f"{env_name} is missing.")
    return raw_model.strip()


def get_default_provider_chain() -> list[str] | None:
    """Return optional global provider chain override from LLM_DEFAULT_CHAIN."""
    raw = _clean_env_value(os.getenv("LLM_DEFAULT_CHAIN"))
    if not raw:
        return None
    chain = [item.strip().lower() for item in raw.split(",") if item.strip()]
    return chain or None


def get_task_route_overrides() -> dict[str, list[str]]:
    """Return optional per-task provider chain overrides from LLM_TASK_ROUTES."""
    raw = _clean_env_value(os.getenv("LLM_TASK_ROUTES"))
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigurationError("LLM_TASK_ROUTES must be valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise ConfigurationError("LLM_TASK_ROUTES must be a JSON object.")

    overrides: dict[str, list[str]] = {}
    for task_name, chain in parsed.items():
        if not isinstance(task_name, str) or not task_name.strip():
            raise ConfigurationError("LLM_TASK_ROUTES keys must be non-empty strings.")
        if isinstance(chain, str):
            items = [item.strip().lower() for item in chain.split(",") if item.strip()]
        elif isinstance(chain, list) and all(isinstance(item, str) for item in chain):
            items = [item.strip().lower() for item in chain if item.strip()]
        else:
            raise ConfigurationError(
                f"LLM_TASK_ROUTES[{task_name!r}] must be a list of provider names."
            )
        if items:
            overrides[task_name.strip()] = items
    return overrides


def validate_settings() -> bool:
    """Validate required application settings and return True if valid."""
    get_gemini_api_key()

    raw_model = _resolve_raw_model()
    if raw_model is None or not raw_model.strip():
        raise ConfigurationError("GEMINI_MODEL is missing.")

    return True


def _is_configured_safe(checker) -> bool:
    try:
        checker()
        return True
    except ConfigurationError:
        return False


def _safe_model_summary(provider: str) -> str | None:
    try:
        return redact_secrets(get_provider_model(provider))
    except ConfigurationError:
        return None


def get_safe_config_summary() -> dict[str, object]:
    """Return non-sensitive configuration metadata without exposing secrets."""
    gemini_configured = _is_configured_safe(get_gemini_api_key)
    openai_configured = _is_configured_safe(get_openai_api_key)
    groq_configured = _is_configured_safe(get_groq_api_key)

    try:
        gemini_enabled = is_provider_enabled("gemini")
    except ConfigurationError:
        gemini_enabled = False

    try:
        openai_enabled = is_provider_enabled("openai")
    except ConfigurationError:
        openai_enabled = False

    try:
        groq_enabled = is_provider_enabled("groq")
    except ConfigurationError:
        groq_enabled = False

    try:
        ollama_enabled = is_ollama_enabled()
    except ConfigurationError:
        ollama_enabled = False

    try:
        ollama_url = redact_secrets(get_ollama_base_url())
    except ConfigurationError:
        ollama_url = None

    gemini_sdk = is_sdk_installed("google.genai")
    openai_sdk = is_sdk_installed("openai")
    groq_sdk = is_sdk_installed("groq")

    gemini_model = _safe_model_summary("gemini")
    openai_model = _safe_model_summary("openai")
    groq_model = _safe_model_summary("groq")
    ollama_model = _safe_model_summary("ollama")

    chroma_db_path = redact_secrets(_resolve_chroma_db_path())

    return {
        "gemini_api_key_configured": gemini_configured,
        "openai_api_key_configured": openai_configured,
        "groq_api_key_configured": groq_configured,
        "ollama_enabled": ollama_enabled,
        "gemini_model": gemini_model,
        "chroma_db_path": chroma_db_path,
        "env_file_exists": ENV_FILE.exists(),
        "providers": {
            "gemini": {
                "enabled": gemini_enabled,
                "configured": gemini_enabled and gemini_configured,
                "sdk_installed": gemini_sdk,
                "model": gemini_model,
                "local": False,
            },
            "openai": {
                "enabled": openai_enabled,
                "configured": openai_enabled and openai_configured,
                "sdk_installed": openai_sdk,
                "model": openai_model,
                "local": False,
            },
            "groq": {
                "enabled": groq_enabled,
                "configured": groq_enabled and groq_configured,
                "sdk_installed": groq_sdk,
                "model": groq_model,
                "local": False,
            },
            "ollama": {
                "configured": ollama_enabled and ollama_url is not None,
                "enabled": ollama_enabled,
                "base_url": ollama_url,
                "model": ollama_model,
                "local": True,
            },
        },
    }
