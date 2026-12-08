"""
Reproducible LLM provider comparison harness for AI-M5.

Evaluates quality, latency, token usage, and explicit cost estimates across
providers implementing LLMProvider / StructuredLLMProvider. Never performs
live paid API calls unless `allow_live_calls=True` is explicitly passed.
"""

from dataclasses import dataclass
import json
import math
import time
from typing import Any, Callable

from app.core.exceptions import AIProviderError, AIResponseError
from app.services.grounding_utils import parse_llm_json_object
from app.services.llm_provider import (
    LLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderCapabilities,
    StructuredLLMProvider,
    TaskType,
)
from app.services.provider_registry import ProviderRegistry, provider_registry


@dataclass(frozen=True)
class ProviderPricing:
    """Explicit USD per-1M-token pricing configured by the evaluator."""

    input_usd_per_1m: float
    output_usd_per_1m: float


@dataclass(frozen=True)
class ProviderBenchmarkCase:
    case_id: str
    task_type: TaskType
    prompt: str
    json_mode: bool
    expected_keywords: tuple[str, ...] = ()
    expected_json_keys: tuple[str, ...] = ()


class DeterministicMockProvider:
    """Offline reproducible provider stub for benchmark comparison without API keys."""

    def __init__(
        self,
        name: str,
        model: str,
        responder: Callable[[LLMRequest], tuple[str, dict[str, object]]],
        *,
        supports_json_mode: bool = True,
    ) -> None:
        self.name = name
        self.model = model
        self._responder = responder
        self.capabilities = ProviderCapabilities(
            supports_json_mode=supports_json_mode,
            supports_system_prompt=True,
            is_local=True,
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        text, metadata = self._responder(request)
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            metadata=metadata,
        )

    def generate_response(self, prompt: str) -> str:
        return self.generate(LLMRequest(prompt=prompt)).text


DEFAULT_PROVIDER_CASES: tuple[ProviderBenchmarkCase, ...] = (
    ProviderBenchmarkCase(
        case_id="prov_exam_json",
        task_type="exam_analysis",
        prompt="Grade SQL JOIN answer as JSON.",
        json_mode=True,
        expected_json_keys=("result", "answer_score"),
    ),
    ProviderBenchmarkCase(
        case_id="prov_chatbot_rag",
        task_type="chatbot_rag",
        prompt="Explain LEFT JOIN citing [Reference 1].",
        json_mode=False,
        expected_keywords=("left join", "reference 1"),
    ),
    ProviderBenchmarkCase(
        case_id="prov_code_review_json",
        task_type="code_review",
        prompt="Return structured JSON review for Python syntax error.",
        json_mode=True,
        expected_json_keys=("detected_language", "overall_assessment"),
    ),
    ProviderBenchmarkCase(
        case_id="prov_perf_json",
        task_type="performance_analysis",
        prompt="Interpret student metrics as JSON.",
        json_mode=True,
        expected_json_keys=("overall_performance", "progress"),
    ),
)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _extract_token_usage(
    prompt: str,
    response_text: str,
    metadata: dict[str, object],
) -> tuple[int, int, str]:
    in_tok = metadata.get("input_tokens") or metadata.get("prompt_tokens")
    out_tok = metadata.get("output_tokens") or metadata.get("completion_tokens")
    if isinstance(in_tok, int) and isinstance(out_tok, int):
        return in_tok, out_tok, "provider_metadata"
    return (
        _estimate_tokens(prompt),
        _estimate_tokens(response_text),
        "estimated_chars_div_4",
    )


def build_offline_reference_providers() -> list[StructuredLLMProvider]:
    """Create two deterministic offline mock profiles representing fast vs strict outputs."""

    def strict_responder(req: LLMRequest) -> tuple[str, dict[str, object]]:
        if req.task_type == "exam_analysis":
            text = json.dumps({"result": "Correct", "answer_score": 92})
        elif req.task_type == "code_review":
            text = json.dumps(
                {"detected_language": "Python", "overall_assessment": "syntax_invalid"}
            )
        elif req.task_type == "performance_analysis":
            text = json.dumps({"overall_performance": "Good", "progress": "Improving"})
        else:
            text = "LEFT JOIN returns all left rows and matching right rows [Reference 1]."
        return text, {"input_tokens": 120, "output_tokens": 32}

    def noisy_responder(req: LLMRequest) -> tuple[str, dict[str, object]]:
        if req.task_type == "exam_analysis":
            text = json.dumps({"result": "Correct", "answer_score": 90})
        elif req.task_type == "code_review":
            text = "Not valid JSON review output"
        elif req.task_type == "performance_analysis":
            text = json.dumps({"overall_performance": "Good", "progress": "Improving"})
        else:
            text = "LEFT JOIN keeps left rows."
        return text, {}

    return [
        DeterministicMockProvider("mock_strict_profile", "mock-strict-v1", strict_responder),
        DeterministicMockProvider("mock_noisy_profile", "mock-noisy-v1", noisy_responder),
    ]


def compare_llm_providers(
    cases: tuple[ProviderBenchmarkCase, ...] = DEFAULT_PROVIDER_CASES,
    *,
    providers: list[LLMProvider] | None = None,
    registry: ProviderRegistry | None = None,
    pricing: dict[str, ProviderPricing] | None = None,
    allow_live_calls: bool = False,
) -> dict[str, Any]:
    """
    Compare providers across latency, schema/format validity, quality, tokens, and cost.

    When `allow_live_calls=False` (default), remote registry providers are recorded as
    `skipped_offline_policy` and never called over the network.
    """
    pricing_map = pricing or {}
    reg = registry if registry is not None else provider_registry
    active_providers = providers if providers is not None else build_offline_reference_providers()

    results: list[dict[str, Any]] = []

    for provider in active_providers:
        p_name = str(getattr(provider, "name", type(provider).__name__))
        p_model = str(getattr(provider, "model", "unknown"))
        latencies_ms: list[float] = []
        json_cases = 0
        json_valid = 0
        quality_hits = 0
        errors = 0
        total_in_tokens = 0
        total_out_tokens = 0
        token_sources: set[str] = set()

        for case in cases:
            req = LLMRequest(
                prompt=case.prompt,
                task_type=case.task_type,
                json_mode=case.json_mode,
            )
            t0 = time.perf_counter()
            try:
                if hasattr(provider, "generate"):
                    resp = provider.generate(req)  # type: ignore[attr-defined]
                    text = resp.text
                    meta = dict(resp.metadata)
                    p_model = resp.model or p_model
                else:
                    text = provider.generate_response(case.prompt)
                    meta = {}
            except (AIProviderError, AIResponseError, Exception):
                errors += 1
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                continue

            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            in_tok, out_tok, tok_src = _extract_token_usage(case.prompt, text, meta)
            total_in_tokens += in_tok
            total_out_tokens += out_tok
            token_sources.add(tok_src)

            case_ok = True
            if case.json_mode:
                json_cases += 1
                try:
                    parsed = parse_llm_json_object(text, context_label=case.task_type)
                    if all(k in parsed for k in case.expected_json_keys):
                        json_valid += 1
                    else:
                        case_ok = False
                except AIResponseError:
                    case_ok = False
            if case.expected_keywords:
                lowered = text.lower()
                if not all(kw in lowered for kw in case.expected_keywords):
                    case_ok = False

            if case_ok:
                quality_hits += 1

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, math.ceil(0.95 * len(sorted_lat)) - 1) if sorted_lat else 0

        price = pricing_map.get(p_name)
        est_cost = (
            round(
                (total_in_tokens / 1_000_000.0) * price.input_usd_per_1m
                + (total_out_tokens / 1_000_000.0) * price.output_usd_per_1m,
                6,
            )
            if price is not None
            else None
        )

        results.append({
            "provider": p_name,
            "model": p_model,
            "mode": "offline_mock_or_injected",
            "cases_run": len(cases),
            "error_count": errors,
            "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else None,
            "p95_latency_ms": round(sorted_lat[p95_idx], 3) if sorted_lat else None,
            "json_validity_rate": round(json_valid / json_cases, 4) if json_cases else None,
            "quality_match_rate": round(quality_hits / len(cases), 4) if cases else None,
            "total_input_tokens": total_in_tokens,
            "total_output_tokens": total_out_tokens,
            "token_accounting": (
                next(iter(token_sources)) if len(token_sources) == 1 else "mixed"
            ),
            "estimated_cost_usd": est_cost,
        })

    skipped_registered: list[dict[str, str]] = []
    if not allow_live_calls:
        for name in reg.list_providers():
            skipped_registered.append({
                "provider": name,
                "status": "skipped_offline_policy",
                "configured_in_env": str(reg.is_available(name)),
            })

    return {
        "allow_live_calls": allow_live_calls,
        "evaluated_providers": results,
        "skipped_live_providers": skipped_registered,
    }
