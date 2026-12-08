from app.services.gemini_adapter import GeminiAdapter
from app.services.llm_provider import LLMProvider, LLMRequest, TaskType
from app.services.llm_router import LLMRouter, llm_router


class GeminiService:
    """Backward-compatible facade supporting direct provider injection and task routing."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        router: LLMRouter | None = None,
    ) -> None:
        self._explicit_provider = provider
        self.provider: LLMProvider = (
            provider if provider is not None else GeminiAdapter()
        )
        self.router: LLMRouter = router if router is not None else llm_router
        self.model = getattr(self.provider, "model", None)

    def generate_response(self, prompt: str) -> str:
        """Generate a text response using the configured LLM provider."""
        return self.provider.generate_response(prompt)

    def generate_for_task(
        self,
        prompt: str,
        *,
        task_type: TaskType = "general",
        json_mode: bool = False,
        fallback_on_response_error: bool = False,
    ) -> str:
        """Generate a response via task routing while respecting monkeypatches/injection."""
        if "generate_response" in self.__dict__:
            return self.generate_response(prompt)

        if type(self).generate_response is not _DEFAULT_GENERATE_RESPONSE:
            return self.generate_response(prompt)

        if self._explicit_provider is not None:
            if hasattr(self._explicit_provider, "generate"):
                return self._explicit_provider.generate(
                    LLMRequest(
                        prompt=prompt,
                        task_type=task_type,
                        json_mode=json_mode,
                        fallback_on_response_error=fallback_on_response_error,
                    )
                ).text
            return self._explicit_provider.generate_response(prompt)

        return self.router.generate_response(
            prompt,
            task_type=task_type,
            json_mode=json_mode,
            fallback_on_response_error=fallback_on_response_error,
        )


_DEFAULT_GENERATE_RESPONSE = GeminiService.generate_response

gemini_service = GeminiService()
