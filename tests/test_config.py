import inspect
import json
import os
import subprocess
import sys

import pytest

from app.core import config
from app.core.exceptions import ConfigurationError
from app.core.logging import REDACTED


def test_missing_api_key_raises_configuration_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ConfigurationError, match="missing"):
        config.get_gemini_api_key()

    with pytest.raises(ValueError):
        config.validate_settings()


@pytest.mark.parametrize("bad_value", ["", "   ", "\t\n"])
def test_empty_and_whitespace_api_key_rejected(monkeypatch, bad_value):
    monkeypatch.setenv("GEMINI_API_KEY", bad_value)

    with pytest.raises(ConfigurationError, match="empty"):
        config.get_gemini_api_key()

    with pytest.raises(ConfigurationError):
        config.validate_settings()


@pytest.mark.parametrize(
    "placeholder",
    [
        "your-gemini-api-key-here",
        "YOUR-GEMINI-API-KEY-HERE",
        "  your-gemini-api-key-here  ",
        "your_gemini_api_key_here",
        "your-api-key-here",
        "your_api_key_here",
        "replace-with-your-api-key",
        "changeme",
    ],
)
def test_placeholder_api_key_rejected(monkeypatch, placeholder):
    monkeypatch.setenv("GEMINI_API_KEY", placeholder)

    with pytest.raises(ConfigurationError, match="placeholder"):
        config.get_gemini_api_key()

    with pytest.raises(ConfigurationError):
        config.validate_settings()


def test_valid_api_key_accepted_and_stripped(monkeypatch):
    synthetic_key = "AIzaSySyntheticValidTestKey1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", f"  {synthetic_key}  ")
    monkeypatch.setenv("GEMINI_MODEL", "  gemini-2.5-flash  ")

    assert config.get_gemini_api_key() == synthetic_key
    assert config.validate_settings() is True


def test_missing_or_blank_model_raises_configuration_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticValidTestKey1234567890")
    monkeypatch.setenv("GEMINI_MODEL", "   ")

    with pytest.raises(ConfigurationError, match="GEMINI_MODEL"):
        config.validate_settings()


def test_env_var_takes_precedence_over_dotenv(monkeypatch, tmp_path):
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "GEMINI_API_KEY=dotenv-file-synthetic-key-999\n",
        encoding="utf-8",
    )

    assert inspect.signature(config.load_env).parameters["override"].default is False

    # Existing process env var must not be overridden by .env
    monkeypatch.setenv("GEMINI_API_KEY", "process-env-synthetic-key-111")
    config.load_env(env_file=dotenv_path)
    assert config.get_gemini_api_key() == "process-env-synthetic-key-111"

    # When absent from process env, .env value is loaded
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    config.load_env(env_file=dotenv_path)
    assert config.get_gemini_api_key() == "dotenv-file-synthetic-key-999"


def test_import_time_process_env_precedence_and_stripping():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(config.BASE_DIR)
    env["GEMINI_API_KEY"] = "  process-env-synthetic-key-import-001  "
    env["GEMINI_MODEL"] = "  gemini-2.5-pro  "
    env["CHROMA_DB_PATH"] = "  ./custom_chroma_dir  "

    script = (
        "import app.core.config as cfg\n"
        "assert cfg.GEMINI_API_KEY == 'process-env-synthetic-key-import-001'\n"
        "assert cfg.GEMINI_MODEL == 'gemini-2.5-pro'\n"
        "assert cfg.CHROMA_DB_PATH == './custom_chroma_dir'\n"
        "assert cfg.get_gemini_api_key() == 'process-env-synthetic-key-import-001'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_import_config_and_unrelated_modules_without_api_key():
    env = os.environ.copy()
    env["PYTHONPATH"] = str(config.BASE_DIR)
    env.pop("GEMINI_API_KEY", None)
    env.pop("GEMINI_MODEL", None)

    script = (
        "import dotenv\n"
        "dotenv.load_dotenv = lambda *args, **kwargs: False\n"
        "import app.core.config as cfg\n"
        "import app.core.exceptions\n"
        "import app.core.logging\n"
        "import app.rag.document_loader\n"
        "import app.rag.rag_pipeline\n"
        "import app.rag.text_chunker\n"
        "import app.schemas.exam_schema\n"
        "import app.schemas.performance_schema\n"
        "assert cfg.GEMINI_API_KEY is None\n"
        "assert cfg.GEMINI_MODEL == cfg.DEFAULT_GEMINI_MODEL\n"
        "summary = cfg.get_safe_config_summary()\n"
        "assert summary['gemini_api_key_configured'] is False\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_backward_compatibility_with_existing_config_imports(monkeypatch):
    from app.core.config import (
        BASE_DIR,
        CHROMA_DB_PATH,
        DEFAULT_GEMINI_MODEL,
        ENV_FILE,
        GEMINI_API_KEY,
        GEMINI_MODEL,
        get_gemini_api_key,
        get_safe_config_summary,
        validate_settings,
    )

    assert BASE_DIR.exists()
    assert ENV_FILE.name == ".env"
    assert isinstance(DEFAULT_GEMINI_MODEL, str) and DEFAULT_GEMINI_MODEL
    assert isinstance(GEMINI_MODEL, str) and GEMINI_MODEL
    assert isinstance(CHROMA_DB_PATH, str) and CHROMA_DB_PATH
    assert GEMINI_API_KEY is None or isinstance(GEMINI_API_KEY, str)
    assert callable(get_gemini_api_key)
    assert callable(get_safe_config_summary)
    assert callable(validate_settings)

    monkeypatch.setattr(config, "GEMINI_API_KEY", "AIzaSySyntheticCompatTestKey1234567")
    assert validate_settings() is True

    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    with pytest.raises(ValueError):
        validate_settings()


def test_safe_config_summary_never_exposes_key(monkeypatch):
    synthetic_key = "AIzaSySyntheticHiddenSummaryKey12345"
    monkeypatch.setenv("GEMINI_API_KEY", synthetic_key)
    monkeypatch.setenv("GEMINI_MODEL", "  gemini-2.5-flash  ")

    summary = config.get_safe_config_summary()
    serialized = json.dumps(summary)

    assert summary["gemini_api_key_configured"] is True
    assert summary["gemini_model"] == "gemini-2.5-flash"
    assert "chroma_db_path" in summary
    assert "env_file_exists" in summary
    assert synthetic_key not in serialized
    assert synthetic_key[:6] not in serialized
    assert synthetic_key[-4:] not in serialized

    # Verify secret-like text in non-secret fields is redacted via Step 1 utilities
    monkeypatch.setenv("GEMINI_MODEL", f"model-with-{synthetic_key}")
    redacted_summary = config.get_safe_config_summary()
    assert synthetic_key not in redacted_summary["gemini_model"]
    assert REDACTED in redacted_summary["gemini_model"]

    # Also verify summary reports False cleanly when key is invalid/missing
    monkeypatch.setenv("GEMINI_API_KEY", "your-gemini-api-key-here")
    invalid_summary = config.get_safe_config_summary()
    assert invalid_summary["gemini_api_key_configured"] is False


def test_multi_provider_config_and_safe_summary(monkeypatch):
    openai_key = "sk-proj-SyntheticOpenAIKey9876543210"
    groq_key = "gsk_SyntheticGroqKey9876543210abcd"

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_ENABLED", raising=False)

    assert config.is_ollama_enabled() is False

    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        config.get_openai_api_key()
    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        config.get_groq_api_key()

    monkeypatch.setenv("OPENAI_API_KEY", f"  {openai_key}  ")
    monkeypatch.setenv("GROQ_API_KEY", f"  {groq_key}  ")
    monkeypatch.setenv("OLLAMA_BASE_URL", " http://localhost:11434/ ")
    monkeypatch.setenv("OLLAMA_ENABLED", "true")

    assert config.get_openai_api_key() == openai_key
    assert config.get_groq_api_key() == groq_key
    assert config.get_ollama_base_url() == "http://localhost:11434"
    assert config.is_ollama_enabled() is True
    assert config.get_provider_model("openai") == config.DEFAULT_OPENAI_MODEL
    assert config.get_provider_model("groq") == config.DEFAULT_GROQ_MODEL
    assert config.get_provider_model("ollama") == config.DEFAULT_OLLAMA_MODEL

    summary = config.get_safe_config_summary()
    serialized = json.dumps(summary)
    assert summary["openai_api_key_configured"] is True
    assert summary["groq_api_key_configured"] is True
    assert summary["ollama_enabled"] is True
    assert isinstance(summary["providers"]["openai"]["sdk_installed"], bool)
    assert isinstance(summary["providers"]["groq"]["sdk_installed"], bool)
    assert summary["providers"]["ollama"]["local"] is True
    assert openai_key not in serialized
    assert groq_key not in serialized


def test_routing_overrides_and_invalid_ollama_config(monkeypatch):
    monkeypatch.setenv("LLM_DEFAULT_CHAIN", " gemini , groq , ollama ")
    assert config.get_default_provider_chain() == ["gemini", "groq", "ollama"]

    monkeypatch.setenv("LLM_TASK_ROUTES", '{"exam_analysis": ["gemini", "openai"]}')
    assert config.get_task_route_overrides() == {"exam_analysis": ["gemini", "openai"]}

    monkeypatch.setenv("LLM_TASK_ROUTES", "not-json")
    with pytest.raises(ConfigurationError, match="LLM_TASK_ROUTES"):
        config.get_task_route_overrides()

    monkeypatch.setenv("OLLAMA_BASE_URL", "localhost:11434")
    with pytest.raises(ConfigurationError, match="OLLAMA_BASE_URL"):
        config.get_ollama_base_url()

    monkeypatch.setenv("OLLAMA_ENABLED", "maybe")
    with pytest.raises(ConfigurationError, match="OLLAMA_ENABLED"):
        config.is_ollama_enabled()


def test_provider_enablement_timeouts_base_urls_and_retries(monkeypatch):
    monkeypatch.setenv("GEMINI_ENABLED", "false")
    monkeypatch.setenv("OPENAI_ENABLED", "0")
    monkeypatch.setenv("GROQ_ENABLED", "yes")
    assert config.is_provider_enabled("gemini") is False
    assert config.is_provider_enabled("openai") is False
    assert config.is_provider_enabled("groq") is True

    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.com/v1/")
    assert config.get_provider_base_url("openai") == "https://proxy.example.com/v1"
    monkeypatch.setenv("GROQ_BASE_URL", "not-http")
    with pytest.raises(ConfigurationError, match="GROQ_BASE_URL"):
        config.get_provider_base_url("groq")

    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "15.5")
    assert config.get_provider_timeout("openai") == 15.5
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "-1")
    with pytest.raises(ConfigurationError, match="OPENAI_TIMEOUT_SECONDS"):
        config.get_provider_timeout("openai")

    monkeypatch.setenv("LLM_TRANSIENT_RETRIES", "5")
    assert config.get_llm_transient_retries() == config.MAX_LLM_TRANSIENT_RETRIES
    monkeypatch.setenv("LLM_TRANSIENT_RETRIES", "-2")
    with pytest.raises(ConfigurationError, match="LLM_TRANSIENT_RETRIES"):
        config.get_llm_transient_retries()


