from dataclasses import dataclass
from typing import Callable

from app.core.config import (
    get_gemini_api_key,
    get_groq_api_key,
    get_ollama_base_url,
    get_openai_api_key,
    get_provider_model,
    is_ollama_enabled,
)
from app.core.exceptions import ConfigurationError
from app.services.llm_provider import ProviderCapabilities, StructuredLLMProvider


@dataclass(frozen=True)
class ProviderSpec:
    """Metadata and lazy factory registration for a text-generation provider."""

    name: str
    capabilities: ProviderCapabilities
    is_configured: Callable[[], bool]
    factory: Callable[[], StructuredLLMProvider]


def _check_gemini_configured() -> bool:
    try:
        get_gemini_api_key()
        return True
    except ConfigurationError:
        return False


def _check_openai_configured() -> bool:
    try:
        get_openai_api_key()
        return True
    except ConfigurationError:
        return False


def _check_groq_configured() -> bool:
    try:
        get_groq_api_key()
        return True
    except ConfigurationError:
        return False


def _check_ollama_configured() -> bool:
    try:
        if not is_ollama_enabled():
            return False
        get_ollama_base_url()
        get_provider_model("ollama")
        return True
    except ConfigurationError:
        return False


def _build_gemini_adapter() -> StructuredLLMProvider:
    from app.services.gemini_adapter import GeminiAdapter

    return GeminiAdapter()


def _build_openai_adapter() -> StructuredLLMProvider:
    from app.services.providers.openai_adapter import OpenAIAdapter

    return OpenAIAdapter()


def _build_groq_adapter() -> StructuredLLMProvider:
    from app.services.providers.groq_adapter import GroqAdapter

    return GroqAdapter()


def _build_ollama_adapter() -> StructuredLLMProvider:
    from app.services.providers.ollama_adapter import OllamaAdapter

    return OllamaAdapter()


class ProviderRegistry:
    """Lazy registry of supported LLM providers and their capabilities."""

    def __init__(self) -> None:
        self._specs: dict[str, ProviderSpec] = {}
        self._instances: dict[str, StructuredLLMProvider] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            ProviderSpec(
                name="gemini",
                capabilities=ProviderCapabilities(
                    supports_json_mode=True,
                    supports_system_prompt=True,
                    is_local=False,
                ),
                is_configured=_check_gemini_configured,
                factory=_build_gemini_adapter,
            )
        )
        self.register(
            ProviderSpec(
                name="openai",
                capabilities=ProviderCapabilities(
                    supports_json_mode=True,
                    supports_system_prompt=True,
                    is_local=False,
                ),
                is_configured=_check_openai_configured,
                factory=_build_openai_adapter,
            )
        )
        self.register(
            ProviderSpec(
                name="groq",
                capabilities=ProviderCapabilities(
                    supports_json_mode=True,
                    supports_system_prompt=True,
                    is_local=False,
                ),
                is_configured=_check_groq_configured,
                factory=_build_groq_adapter,
            )
        )
        self.register(
            ProviderSpec(
                name="ollama",
                capabilities=ProviderCapabilities(
                    supports_json_mode=True,
                    supports_system_prompt=True,
                    is_local=True,
                ),
                is_configured=_check_ollama_configured,
                factory=_build_ollama_adapter,
            )
        )

    def register(self, spec: ProviderSpec) -> None:
        """Register or replace a provider specification."""
        key = spec.name.strip().lower()
        self._specs[key] = spec
        self._instances.pop(key, None)

    def register_instance(self, name: str, provider: StructuredLLMProvider) -> None:
        """Register a pre-built provider instance (useful for testing/injection)."""
        key = name.strip().lower()
        self._specs[key] = ProviderSpec(
            name=key,
            capabilities=getattr(provider, "capabilities", ProviderCapabilities()),
            is_configured=lambda: True,
            factory=lambda p=provider: p,
        )
        self._instances[key] = provider

    def list_providers(self) -> list[str]:
        """Return all registered provider names in registration order."""
        return list(self._specs.keys())

    def is_available(self, name: str) -> bool:
        """Return whether the named provider is registered and configured (no network)."""
        spec = self._specs.get(name.strip().lower())
        if spec is None:
            return False
        return spec.is_configured()

    def get_available_providers(self) -> list[str]:
        """Return registered providers that currently pass local config checks."""
        return [name for name in self._specs if self.is_available(name)]

    def get_capabilities(self, name: str) -> ProviderCapabilities:
        """Return capability metadata for a registered provider."""
        key = name.strip().lower()
        spec = self._specs.get(key)
        if spec is None:
            raise ConfigurationError(f"Unknown LLM provider: {name!r}")
        return spec.capabilities

    def get_provider(self, name: str) -> StructuredLLMProvider:
        """Lazily instantiate and return the registered provider adapter."""
        key = name.strip().lower()
        spec = self._specs.get(key)
        if spec is None:
            raise ConfigurationError(f"Unknown LLM provider: {name!r}")

        if key not in self._instances:
            self._instances[key] = spec.factory()
        return self._instances[key]


provider_registry = ProviderRegistry()
