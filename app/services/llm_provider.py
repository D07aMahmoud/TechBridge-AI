from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from app.core.exceptions import (
    AIProviderAuthError,
    AIProviderError,
    AIResponseError,
    ConfigurationError,
)
from app.core.logging import redact_secrets

TaskType = Literal[
    "chatbot_rag",
    "code_review",
    "exam_analysis",
    "performance_analysis",
    "recommendation",
    "general",
]

_AUTH_ERROR_NAMES = frozenset({
    "AuthenticationError",
    "PermissionDeniedError",
    "Unauthenticated",
    "PermissionDenied",
})


@dataclass(frozen=True)
class ProviderCapabilities:
    """Static capability metadata for a text-generation provider."""

    supports_json_mode: bool = False
    supports_system_prompt: bool = True
    is_local: bool = False
    max_context_tokens: int | None = None


@dataclass(frozen=True)
class LLMRequest:
    """Normalized text-generation request passed to providers."""

    prompt: str
    task_type: TaskType = "general"
    model: str | None = None
    json_mode: bool = False
    temperature: float | None = None
    timeout_seconds: float | None = None
    fallback_on_response_error: bool = False
    max_retries: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Normalized text-generation response returned by providers."""

    text: str
    provider: str
    model: str
    metadata: dict[str, object] = field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal protocol for text-generation LLM providers."""

    def generate_response(self, prompt: str) -> str:
        """Generate a text response for the given prompt."""
        ...


@runtime_checkable
class StructuredLLMProvider(LLMProvider, Protocol):
    """Extended provider protocol supporting structured requests and capabilities."""

    name: str
    capabilities: ProviderCapabilities

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a normalized response for a structured LLMRequest."""
        ...


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    response = getattr(exc, "response", None)
    resp_code = getattr(response, "status_code", None)
    return resp_code if isinstance(resp_code, int) else None


def is_auth_status_error(exc: Exception) -> bool:
    """Detect whether an SDK or HTTP exception represents a 401/403 auth failure."""
    if _extract_status_code(exc) in (401, 403):
        return True
    return type(exc).__name__ in _AUTH_ERROR_NAMES


_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
_NON_RETRYABLE_ERROR_NAMES = frozenset({
    "BadRequestError",
    "NotFoundError",
    "UnprocessableEntityError",
})
_NON_RETRYABLE_ERROR_MARKERS = (
    "not installed",
    "not found",
    "does not exist",
    "is not supported",
    "invalid request",
    "invalid argument",
    "http 400",
    "http 404",
)
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_ERROR_NAMES = frozenset({
    "ServerError",
    "RateLimitError",
    "APITimeoutError",
    "APIConnectionError",
    "Timeout",
    "ReadTimeout",
    "ConnectTimeout",
    "ConnectionError",
    "TimeoutError",
})
_RETRYABLE_ERROR_MARKERS = (
    "timeout",
    "timed out",
    "connection",
    "rate limit",
    "rate limited",
    "too many requests",
    "429",
    "500",
    "502",
    "503",
    "504",
    "service unavailable",
    "temporarily",
    "overloaded",
    "reset by peer",
    "servererror",
)


def wrap_provider_exception(
    provider_name: str,
    action: str,
    exc: Exception,
    logger,
) -> AIProviderError:
    """Log a redacted error and return AIProviderAuthError (401/403) or AIProviderError."""
    exc_name = type(exc).__name__
    status_code = _extract_status_code(exc)
    exc_msg_lower = str(exc).lower()
    logger.error(
        "%s %s (%s): %s",
        provider_name,
        action,
        exc_name,
        redact_secrets(str(exc)),
    )
    if is_auth_status_error(exc):
        return AIProviderAuthError(
            f"{provider_name} authentication/authorization failed ({exc_name}).",
            status_code=status_code,
            retryable=False,
        )

    is_non_retryable = (
        status_code in _NON_RETRYABLE_STATUS_CODES
        or exc_name in _NON_RETRYABLE_ERROR_NAMES
        or any(marker in exc_msg_lower for marker in _NON_RETRYABLE_ERROR_MARKERS)
    )
    if is_non_retryable:
        return AIProviderError(
            f"{provider_name} {action} ({exc_name}).",
            status_code=status_code,
            retryable=False,
        )

    is_retryable = (
        status_code in _RETRYABLE_STATUS_CODES
        or exc_name in _RETRYABLE_ERROR_NAMES
        or any(marker in exc_msg_lower for marker in _RETRYABLE_ERROR_MARKERS)
    )
    return AIProviderError(
        f"{provider_name} {action} ({exc_name}).",
        status_code=status_code,
        retryable=is_retryable if is_retryable else None,
    )


def is_retryable_provider_error(exc: Exception) -> bool:
    """Return True only for bounded-retryable transient provider failures."""
    if isinstance(
        exc,
        (
            ValueError,
            ConfigurationError,
            AIProviderAuthError,
            AIResponseError,
        ),
    ):
        return False

    if not isinstance(exc, AIProviderError):
        return False

    explicit_retryable = getattr(exc, "retryable", None)
    if explicit_retryable is False:
        return False
    if explicit_retryable is True:
        return True

    status_code = getattr(exc, "status_code", None)
    if status_code in _NON_RETRYABLE_STATUS_CODES:
        return False
    if status_code in _RETRYABLE_STATUS_CODES:
        return True

    message = str(exc).lower()
    if any(marker in message for marker in _NON_RETRYABLE_ERROR_MARKERS):
        return False

    return any(marker in message for marker in _RETRYABLE_ERROR_MARKERS)


def build_usage_metadata(
    *,
    input_tokens: Any = None,
    output_tokens: Any = None,
    total_tokens: Any = None,
) -> dict[str, object]:
    """Normalize integer token-usage counts when reported by a provider."""
    metadata: dict[str, object] = {}
    if isinstance(input_tokens, int) and not isinstance(input_tokens, bool) and input_tokens >= 0:
        metadata["input_tokens"] = input_tokens
    if isinstance(output_tokens, int) and not isinstance(output_tokens, bool) and output_tokens >= 0:
        metadata["output_tokens"] = output_tokens
    if isinstance(total_tokens, int) and not isinstance(total_tokens, bool) and total_tokens >= 0:
        metadata["total_tokens"] = total_tokens
    return metadata

