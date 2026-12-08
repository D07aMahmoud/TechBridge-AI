class TechBridgeError(Exception):
    """Base exception for all TechBridge AI application errors."""


class ConfigurationError(TechBridgeError, ValueError):
    """Raised when required application configuration is missing or invalid."""


class AIServiceError(TechBridgeError):
    """Base exception for AI provider and response handling errors."""


class AIProviderError(AIServiceError):
    """Raised when an external AI provider call fails or is unavailable."""

    def __init__(
        self,
        message: str = "",
        *,
        status_code: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class AIProviderAuthError(AIProviderError):
    """Raised when an AI provider rejects authentication or authorization (401/403)."""


class AIResponseError(AIServiceError, ValueError):
    """Raised when an AI provider returns an empty or invalid response."""
