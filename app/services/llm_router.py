from collections.abc import Mapping, Sequence

from app.core.config import (
    MAX_LLM_TRANSIENT_RETRIES,
    get_default_provider_chain,
    get_llm_transient_retries,
    get_task_route_overrides,
)
from app.core.exceptions import (
    AIProviderAuthError,
    AIProviderError,
    AIResponseError,
    ConfigurationError,
)
from app.core.logging import get_logger, redact_secrets
from app.services.llm_provider import (
    LLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderCapabilities,
    TaskType,
    is_retryable_provider_error,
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


def _classify_failure(exc: Exception) -> str:
    if isinstance(exc, AIResponseError):
        return "invalid_provider_response"
    if isinstance(exc, ConfigurationError):
        return "provider_unavailable"
    if isinstance(exc, AIProviderError) and "not installed" in str(exc).lower():
        return "provider_unavailable"
    return "provider_request_failed"


class LLMRouter:
    """Task-based router with configurable fallback chains and bounded transient retries."""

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
        max_transient_retries: int | None = None,
    ) -> None:
        self.registry = registry if registry is not None else provider_registry
        self._explicit_routes: dict[str, list[str]] | None = (
            {k: [p.strip().lower() for p in v if p.strip()] for k, v in task_routes.items()}
            if task_routes is not None
            else None
        )
        self._max_transient_retries = max_transient_retries
        self.last_routing_status: dict[str, object] | None = None

    def _effective_max_retries(self, request: LLMRequest) -> int:
        if request.max_retries is not None:
            raw = request.max_retries
        elif self._max_transient_retries is not None:
            raw = self._max_transient_retries
        else:
            raw = get_llm_transient_retries()
        return max(0, min(int(raw), MAX_LLM_TRANSIENT_RETRIES))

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
        """Resolve ordered, currently configured and available providers for the request."""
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
            response = provider.generate(request)  # type: ignore[no-any-return]
            if not isinstance(response, LLMResponse) or not isinstance(response.text, str) or not response.text.strip():
                raise AIResponseError(
                    f"{provider_name} returned an empty or malformed response object."
                )
            return response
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

        chain = self._get_chain_for_task(request.task_type)
        candidates = self.resolve_candidates(request)
        if not candidates:
            diag = (
                [self.registry.diagnose_availability(name) for name in chain]
                if hasattr(self.registry, "diagnose_availability")
                else []
            )
            details = "; ".join(
                f"{item['provider']}: {item['reason']}" for item in diag if isinstance(item, dict)
            )
            self.last_routing_status = {
                "outcome": "provider_unavailable",
                "task_type": request.task_type,
                "diagnostics": diag,
            }
            suffix = f" ({details})" if details else ""
            raise ConfigurationError(
                f"No configured LLM provider available for task '{request.task_type}'{suffix}."
            )

        max_retries = self._effective_max_retries(request)
        failures: list[dict[str, str]] = []
        attempted_providers: list[str] = []
        last_exc: Exception | None = None

        for index, provider_name in enumerate(candidates):
            provider = self.registry.get_provider(provider_name)
            attempted_providers.append(provider_name)

            for attempt_num in range(1, max_retries + 2):
                try:
                    raw_response = self._invoke_provider(provider_name, provider, request)
                    enriched_meta = dict(raw_response.metadata or {})
                    enriched_meta.update({
                        "fallback_used": index > 0,
                        "attempted_providers": list(attempted_providers),
                        "attempt_count_for_winner": attempt_num,
                        "failed_attempts": list(failures),
                        "routing_outcome": (
                            "fallback_success" if index > 0 else "primary_success"
                        ),
                    })
                    final_response = LLMResponse(
                        text=raw_response.text,
                        provider=raw_response.provider or provider_name,
                        model=raw_response.model or str(getattr(provider, "model", "") or ""),
                        metadata=enriched_meta,
                    )
                    self.last_routing_status = {
                        "outcome": enriched_meta["routing_outcome"],
                        "task_type": request.task_type,
                        "provider": final_response.provider,
                        "model": final_response.model,
                        "attempted_providers": list(attempted_providers),
                        "failed_attempts": list(failures),
                    }
                    return final_response
                except (
                    ValueError,
                    ConfigurationError,
                    AIProviderAuthError,
                ) as exc:
                    if isinstance(exc, AIResponseError) and request.fallback_on_response_error:
                        failures.append({
                            "provider": provider_name,
                            "category": _classify_failure(exc),
                            "error_type": type(exc).__name__,
                            "message": redact_secrets(str(exc)),
                        })
                        last_exc = exc
                        if index + 1 < len(candidates):
                            logger.warning(
                                "LLM provider '%s' returned invalid/empty response for task '%s'; falling back.",
                                provider_name,
                                request.task_type,
                            )
                        break

                    self.last_routing_status = {
                        "outcome": _classify_failure(exc),
                        "task_type": request.task_type,
                        "provider": provider_name,
                        "error_type": type(exc).__name__,
                    }
                    raise
                except AIProviderError as exc:
                    retryable = is_retryable_provider_error(exc)
                    if retryable and attempt_num <= max_retries:
                        logger.warning(
                            "Transient error from '%s' for task '%s' (attempt %d/%d, %s); retrying once.",
                            provider_name,
                            request.task_type,
                            attempt_num,
                            max_retries + 1,
                            type(exc).__name__,
                        )
                        continue

                    failures.append({
                        "provider": provider_name,
                        "category": _classify_failure(exc),
                        "error_type": type(exc).__name__,
                        "message": redact_secrets(str(exc)),
                    })
                    last_exc = exc
                    if index + 1 < len(candidates):
                        logger.warning(
                            "LLM provider '%s' failed for task '%s' (%s); falling back.",
                            provider_name,
                            request.task_type,
                            type(exc).__name__,
                        )
                    break

        summary = "; ".join(
            f"{item['provider']} ({item['category']} - {item['error_type']}: {item['message']})"
            for item in failures
        )
        self.last_routing_status = {
            "outcome": "all_fallbacks_exhausted",
            "task_type": request.task_type,
            "attempted_providers": attempted_providers,
            "failed_attempts": failures,
        }
        if failures and all(item["category"] == "invalid_provider_response" for item in failures):
            raise AIResponseError(
                f"All LLM fallbacks exhausted with invalid responses for task '{request.task_type}': {summary}"
            ) from last_exc
        raise AIProviderError(
            f"All LLM fallbacks exhausted for task '{request.task_type}': {summary}"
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