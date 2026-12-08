from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from app.core.exceptions import AIProviderAuthError, AIProviderError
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


def is_auth_status_error(exc: Exception) -> bool:
    """Detect whether an SDK or HTTP exception represents a 401/403 auth failure."""
    status_code = getattr(exc, "status_code", None)
    if status_code in (401, 403):
        return True

    code = getattr(exc, "code", None)
    if code in (401, 403):
        return True

    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) in (401, 403):
        return True

    return type(exc).__name__ in _AUTH_ERROR_NAMES


def wrap_provider_exception(
    provider_name: str,
    action: str,
    exc: Exception,
    logger,
) -> AIProviderError:
    """Log a redacted error and return AIProviderAuthError (401/403) or AIProviderError."""
    exc_name = type(exc).__name__
    logger.error(
        "%s %s (%s): %s",
        provider_name,
        action,
        exc_name,
        redact_secrets(str(exc)),
    )
    if is_auth_status_error(exc):
        return AIProviderAuthError(
            f"{provider_name} authentication/authorization failed ({exc_name})."
        )
    return AIProviderError(
        f"{provider_name} {action} ({exc_name})."
    )

