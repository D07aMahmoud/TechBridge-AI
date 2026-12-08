from collections.abc import Mapping, Sequence

from app.core.config import (
    get_default_provider_chain,
    get_task_route_overrides,
)
from app.core.exceptions import (
    AIProviderAuthError,
    AIProviderError,
    AIResponseError,
    ConfigurationError,
)
from app.core.logging import get_logger
from app.services.llm_provider import (
    LLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderCapabilities,
    TaskType,
)
from app.services.provider_registry import ProviderRegistry, provider_registry

logger = get_logger(__name__)

DEFAULT_TASK_ROUTES: dict[str, tuple[str, ...]] = {
    "exam_analysis": ("gemini", "openai", "groq", "ollama"),
    "performance_analysis": ("gemini", "openai", "groq", "ollama"),
    "code_review": ("gemini", "openai", "groq", "ollama"),
    "chatbot_rag": ("gemini", "groq", "openai", "ollama"),
    "recommendation": ("gemini", "groq", "openai", "ollama"),
    "general": ("gemini", "openai", "groq", "ollama"),
}


class LLMRouter:
    """Task-based router with configurable primary/fallback provider chains."""

    name = "router"
    capabilities = ProviderCapabilities(
        supports_json_mode=True,
        supports_system_prompt=True,
        is_local=False,
    )

    def __init__(
        self,
        registry: ProviderRegistry | None = None,
        task_routes: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self.registry = registry if registry is not None else provider_registry
        self._explicit_routes: dict[str, list[str]] | None = (
            {k: [p.strip().lower() for p in v if p.strip()] for k, v in task_routes.items()}
            if task_routes is not None
            else None
        )

    def _get_chain_for_task(self, task_type: str) -> list[str]:
        if self._explicit_routes is not None:
            if task_type in self._explicit_routes:
                return list(self._explicit_routes[task_type])
            if "general" in self._explicit_routes:
                return list(self._explicit_routes["general"])

        overrides = get_task_route_overrides()
        if task_type in overrides:
            return overrides[task_type]

        default_override = get_default_provider_chain()
        if default_override is not None:
            return default_override

        return list(DEFAULT_TASK_ROUTES.get(task_type, DEFAULT_TASK_ROUTES["general"]))

    def resolve_candidates(self, request: LLMRequest) -> list[str]:
        """Resolve ordered, currently configured providers eligible for the request."""
        chain = self._get_chain_for_task(request.task_type)
        candidates: list[str] = []

        for provider_name in chain:
            normalized = provider_name.strip().lower()
            if normalized in candidates:
                continue
            if not self.registry.is_available(normalized):
                continue
            if request.json_mode and not self.registry.get_capabilities(normalized).supports_json_mode:
                continue
            candidates.append(normalized)

        return candidates

    def _invoke_provider(
        self,
        provider_name: str,
        provider: LLMProvider,
        request: LLMRequest,
    ) -> LLMResponse:
        if hasattr(provider, "generate"):
            return provider.generate(request)  # type: ignore[no-any-return]
        text = provider.generate_response(request.prompt)
        if not isinstance(text, str) or not text.strip():
            raise AIResponseError(f"{provider_name} returned an empty or invalid response.")
        return LLMResponse(
            text=text,
            provider=provider_name,
            model=str(getattr(provider, "model", "") or ""),
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a request using the task's primary/fallback provider chain."""
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        candidates = self.resolve_candidates(request)
        if not candidates:
            raise ConfigurationError(
                f"No configured LLM provider available for task '{request.task_type}'."
            )

        failures: list[tuple[str, str, str]] = []
        last_exc: Exception | None = None

        for index, provider_name in enumerate(candidates):
            provider = self.registry.get_provider(provider_name)
            try:
                return self._invoke_provider(provider_name, provider, request)
            except (
                ValueError,
                ConfigurationError,
                AIProviderAuthError,
            ) as exc:
                if isinstance(exc, AIResponseError) and request.fallback_on_response_error:
                    failures.append((provider_name, type(exc).__name__, str(exc)))
                    last_exc = exc
                    if index + 1 < len(candidates):
                        logger.warning(
                            "LLM provider '%s' returned invalid/empty response for task '%s'; falling back.",
                            provider_name,
                            request.task_type,
                        )
                    continue
                raise
            except AIProviderError as exc:
                failures.append((provider_name, type(exc).__name__, str(exc)))
                last_exc = exc
                has_next = index + 1 < len(candidates)
                if has_next:
                    logger.warning(
                        "LLM provider '%s' failed for task '%s' (%s); falling back.",
                        provider_name,
                        request.task_type,
                        type(exc).__name__,
                    )

        summary = "; ".join(f"{name} ({err}: {msg})" for name, err, msg in failures)
        if failures and all(err == "AIResponseError" for _, err, _ in failures):
            raise AIResponseError(
                f"All LLM providers returned invalid responses for task '{request.task_type}': {summary}"
            ) from last_exc
        raise AIProviderError(
            f"All LLM providers failed for task '{request.task_type}': {summary}"
        ) from last_exc

    def generate_response(
        self,
        prompt: str,
        *,
        task_type: TaskType = "general",
        json_mode: bool = False,
        fallback_on_response_error: bool = False,
    ) -> str:
        """Generate text for a prompt using task-based routing."""
        return self.generate(
            LLMRequest(
                prompt=prompt,
                task_type=task_type,
                json_mode=json_mode,
                fallback_on_response_error=fallback_on_response_error,
            )
        ).text


llm_router = LLMRouter()
