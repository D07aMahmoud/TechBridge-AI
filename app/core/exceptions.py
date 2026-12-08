class TechBridgeError(Exception):
    """Base exception for all TechBridge AI application errors."""


class ConfigurationError(TechBridgeError, ValueError):
    """Raised when required application configuration is missing or invalid."""


class AIServiceError(TechBridgeError):
    """Base exception for AI provider and response handling errors."""


class AIProviderError(AIServiceError):
    """Raised when an external AI provider call fails or is unavailable."""


class AIProviderAuthError(AIProviderError):
    """Raised when an AI provider rejects authentication or authorization (401/403)."""


class AIResponseError(AIServiceError, ValueError):
    """Raised when an AI provider returns an empty or invalid response."""
