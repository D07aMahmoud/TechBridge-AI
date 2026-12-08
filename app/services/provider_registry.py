from dataclasses import dataclass
from typing import Callable

from app.core.config import (
    get_gemini_api_key,
    get_groq_api_key,
    get_ollama_base_url,
    get_openai_api_key,
    get_provider_model,
    is_ollama_enabled,
    is_provider_enabled,
    is_sdk_installed,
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


def _diagnose_cloud_provider(
    provider: str,
    *,
    sdk_module: str,
    key_getter: Callable[[], str],
) -> dict[str, object]:
    try:
        enabled = is_provider_enabled(provider)
    except ConfigurationError as exc:
        return {
            "provider": provider,
            "available": False,
            "enabled": False,
            "configured": False,
            "dependency_installed": is_sdk_installed(sdk_module),
            "reason": str(exc),
        }
    if not enabled:
        return {
            "provider": provider,
            "available": False,
            "enabled": False,
            "configured": False,
            "dependency_installed": is_sdk_installed(sdk_module),
            "reason": f"{provider.upper()}_ENABLED=false",
        }
    try:
        key_getter()
        get_provider_model(provider)
    except ConfigurationError as exc:
        return {
            "provider": provider,
            "available": False,
            "enabled": True,
            "configured": False,
            "dependency_installed": is_sdk_installed(sdk_module),
            "reason": str(exc),
        }
    dep_ok = is_sdk_installed(sdk_module)
    if not dep_ok:
        return {
            "provider": provider,
            "available": False,
            "enabled": True,
            "configured": True,
            "dependency_installed": False,
            "reason": f"optional SDK '{sdk_module}' is not installed",
        }
    return {
        "provider": provider,
        "available": True,
        "enabled": True,
        "configured": True,
        "dependency_installed": True,
        "reason": "ready",
    }


def _diagnose_ollama() -> dict[str, object]:
    try:
        enabled = is_ollama_enabled()
    except ConfigurationError as exc:
        return {
            "provider": "ollama",
            "available": False,
            "enabled": False,
            "configured": False,
            "dependency_installed": is_sdk_installed("requests"),
            "reason": str(exc),
        }
    if not enabled:
        return {
            "provider": "ollama",
            "available": False,
            "enabled": False,
            "configured": False,
            "dependency_installed": is_sdk_installed("requests"),
            "reason": "OLLAMA_ENABLED=false",
        }
    try:
        get_ollama_base_url()
        get_provider_model("ollama")
    except ConfigurationError as exc:
        return {
            "provider": "ollama",
            "available": False,
            "enabled": True,
            "configured": False,
            "dependency_installed": is_sdk_installed("requests"),
            "reason": str(exc),
        }
    dep_ok = is_sdk_installed("requests")
    return {
        "provider": "ollama",
        "available": dep_ok,
        "enabled": True,
        "configured": True,
        "dependency_installed": dep_ok,
        "reason": "ready" if dep_ok else "missing 'requests' package",
    }


def _check_gemini_configured() -> bool:
    return bool(
        _diagnose_cloud_provider(
            "gemini",
            sdk_module="google.genai",
            key_getter=get_gemini_api_key,
        )["available"]
    )


def _check_openai_configured() -> bool:
    return bool(
        _diagnose_cloud_provider(
            "openai",
            sdk_module="openai",
            key_getter=get_openai_api_key,
        )["available"]
    )


def _check_groq_configured() -> bool:
    return bool(
        _diagnose_cloud_provider(
            "groq",
            sdk_module="groq",
            key_getter=get_groq_api_key,
        )["available"]
    )


def _check_ollama_configured() -> bool:
    return bool(_diagnose_ollama()["available"])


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

    def diagnose_availability(self, name: str) -> dict[str, object]:
        """Return structured non-network diagnostics for why a provider is available or not."""
        key = name.strip().lower()
        if key == "gemini":
            if key in self._instances:
                return {"provider": key, "available": True, "enabled": True, "configured": True, "dependency_installed": True, "reason": "injected instance"}
            return _diagnose_cloud_provider("gemini", sdk_module="google.genai", key_getter=get_gemini_api_key)
        if key == "openai":
            if key in self._instances:
                return {"provider": key, "available": True, "enabled": True, "configured": True, "dependency_installed": True, "reason": "injected instance"}
            return _diagnose_cloud_provider("openai", sdk_module="openai", key_getter=get_openai_api_key)
        if key == "groq":
            if key in self._instances:
                return {"provider": key, "available": True, "enabled": True, "configured": True, "dependency_installed": True, "reason": "injected instance"}
            return _diagnose_cloud_provider("groq", sdk_module="groq", key_getter=get_groq_api_key)
        if key == "ollama":
            if key in self._instances:
                return {"provider": key, "available": True, "enabled": True, "configured": True, "dependency_installed": True, "reason": "injected instance"}
            return _diagnose_ollama()
        spec = self._specs.get(key)
        if spec is None:
            return {"provider": key, "available": False, "enabled": False, "configured": False, "dependency_installed": False, "reason": "unknown provider"}
        ok = spec.is_configured()
        return {"provider": key, "available": ok, "enabled": ok, "configured": ok, "dependency_installed": True, "reason": "ready" if ok else "unconfigured"}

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
