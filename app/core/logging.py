import logging
import os
import re
import sys
from typing import Any

REDACTED = "[REDACTED]"

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Google / Gemini API keys (AIza...)
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}"), REDACTED),
    # OpenAI API keys (sk-... / sk-proj-...)
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), REDACTED),
    # Groq API keys (gsk_...)
    (re.compile(r"\bgsk_[A-Za-z0-9_-]{16,}"), REDACTED),
    # Query parameter keys (?key=... or &key=...)
    (
        re.compile(r"([?&]key=)([^&\s'\"`]+)", re.IGNORECASE),
        rf"\1{REDACTED}",
    ),
    # GEMINI_API_KEY / OPENAI_API_KEY / GROQ_API_KEY assignments
    (
        re.compile(
            r"((?:GEMINI|OPENAI|GROQ)_API_KEY\s*[:=]\s*)(['\"]?)([^\s'\"`&;,)]+)\2"
        ),
        rf"\1\2{REDACTED}\2",
    ),
    # api_key=... / api-key=... / api_key: ...
    (
        re.compile(
            r"(api[_-]?key\s*[:=]\s*)(['\"]?)([^\s'\"`&;,)]+)\2",
            re.IGNORECASE,
        ),
        rf"\1\2{REDACTED}\2",
    ),
    # Bearer <token>
    (
        re.compile(
            r"(Bearer\s+)([A-Za-z0-9._~+/=-]+)",
            re.IGNORECASE,
        ),
        rf"\1{REDACTED}",
    ),
)


def _get_active_api_keys() -> tuple[str, ...]:
    """Safely collect any active API keys from runtime env or loaded config."""
    keys: list[str] = []
    key_names = ("GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY")

    for env_name in key_names:
        env_key = os.getenv(env_name)
        if env_key and env_key.strip() and env_key.strip() not in keys:
            keys.append(env_key.strip())

    config_module = sys.modules.get("app.core.config")
    if config_module is not None:
        for attr_name in key_names:
            cfg_key = getattr(config_module, attr_name, None)
            if (
                isinstance(cfg_key, str)
                and cfg_key.strip()
                and cfg_key.strip() not in keys
            ):
                keys.append(cfg_key.strip())

    return tuple(keys)


def redact_secrets(text: str) -> str:
    """Return text with API keys, tokens, and secret assignments redacted."""
    if not text:
        return text

    sanitized = text
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)

    for active_key in _get_active_api_keys():
        if len(active_key) >= 4 and active_key != REDACTED and active_key in sanitized:
            sanitized = sanitized.replace(active_key, REDACTED)

    return sanitized


def _redact_value(value: Any) -> Any:
    """Recursively redact secrets within strings, exceptions, and containers."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, Exception):
        return redact_secrets(str(value))
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {
            _redact_value(k): _redact_value(v)
            for k, v in value.items()
        }
    return value


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs secrets from log messages and arguments."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        else:
            record.msg = _redact_value(record.msg)

        if record.args:
            record.args = _redact_value(record.args)

        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)

        return True


def _ensure_redacting_filter(target: logging.Filterer) -> None:
    """Attach a SecretRedactingFilter if one is not already present."""
    if not any(
        isinstance(existing, SecretRedactingFilter)
        for existing in target.filters
    ):
        target.addFilter(SecretRedactingFilter())


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger protected by SecretRedactingFilter."""
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        _ensure_redacting_filter(handler)
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            _ensure_redacting_filter(handler)

    _ensure_redacting_filter(logger)

    if logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)

    return logger
