import json

from pydantic import ValidationError

from app.core.exceptions import AIResponseError
from app.schemas.performance_schema import (
    PerformanceAnalysisInput,
    PerformanceAnalysisResult,
)
from app.services.gemini_service import gemini_service
from app.services.performance_metrics import (
    compute_deterministic_metrics,
    validate_analysis_against_metrics,
)


class PerformanceAnalysisService:
    """
    Analyzes student academic performance using deterministic metrics
    paired with LLM-generated educational explanations and recommendations.
    """

    def analyze_performance(
        self,
        performance_data: dict
    ) -> dict:

        # 1. Validate input
        try:
            student_data = PerformanceAnalysisInput(
                **performance_data
            )
        except (ValidationError, TypeError) as error:
            raise ValueError(
                f"Invalid performance data: {error}"
            ) from error

        # 2. Check available data
        if not any([
            student_data.grades,
            student_data.submissions,
            student_data.recurring_errors,
            student_data.exam_assessments,
            student_data.previous_performance
        ]):
            raise ValueError(
                "At least one performance data source is required."
            )

        # 3. Validate grades
        for grade in student_data.grades:
            if grade.score > grade.max_score:
                raise ValueError(
                    f"Score cannot exceed max_score for {grade.subject}."
                )

        # 4. Compute deterministic verified metrics
        metrics = compute_deterministic_metrics(student_data)
        student_information = student_data.model_dump()
        metrics_payload = metrics.to_dict()

        # 5. Prepare AI prompt with trusted verified metrics
        avg_json = (
            metrics.average_score
            if metrics.average_score is not None
            else "null"
        )
        prompt = f"""
You are TechBridge educational AI.

Interpret the student's verified academic metrics and provide
clear educational strengths, weaknesses, recommendations, and summary.

RAW STUDENT DATA:
{json.dumps(student_information, indent=2)}

VERIFIED DETERMINISTIC METRICS (AUTHORITATIVE — DO NOT RECALCULATE OR CONTRADICT):
{json.dumps(metrics_payload, indent=2)}

IMPORTANT RULES:

1. Use ONLY the provided student data and verified deterministic metrics.
2. Do NOT recalculate, alter, or contradict the verified metrics:
   - student_id MUST be "{metrics.student_id}"
   - overall_performance MUST be "{metrics.overall_performance}"
   - average_score MUST be {avg_json}
   - progress MUST be "{metrics.progress}"
3. Never invent grades, submissions, timestamps, or historical records.
4. Do not infer unsupported causes for performance changes.
5. Do not claim statistical confidence without supporting data.
6. If there is insufficient evidence, state that clearly.
7. Explain strengths, weaknesses, and recurring issues grounded in the provided data.
8. Give practical learning recommendations.

Return ONLY valid JSON using this structure:

{{
    "student_id": "{metrics.student_id}",
    "overall_performance": "{metrics.overall_performance}",
    "average_score": {avg_json},
    "strengths": [],
    "weaknesses": [],
    "recurring_issues": [],
    "progress": "{metrics.progress}",
    "recommendations": [],
    "summary": "Performance summary"
}}

Return valid JSON only.
"""

        # 6. Generate AI analysis
        response = gemini_service.generate_for_task(
            prompt,
            task_type="performance_analysis",
            json_mode=True,
            fallback_on_response_error=True,
        )

        if not isinstance(response, str) or not response.strip():
            raise AIResponseError(
                "Failed to generate performance analysis."
            )

        # 7. Parse JSON response and enforce schema + deterministic guardrails
        try:
            response_text = response.strip()

            if response_text.startswith("```"):
                response_text = response_text.split(
                    "\n", 1
                )[1]

                response_text = response_text.rsplit(
                    "```", 1
                )[0].strip()

            result_data = json.loads(response_text)
            if not isinstance(result_data, dict):
                raise AIResponseError(
                    "Invalid AI performance response: expected JSON object."
                )

            analysis = PerformanceAnalysisResult(
                **result_data
            )
            validate_analysis_against_metrics(analysis, metrics)

            return {
                "status": "success",
                "analysis": analysis.model_dump(),
                "metrics": metrics_payload,
            }

        except AIResponseError:
            raise
        except (json.JSONDecodeError, ValidationError, TypeError) as error:
            raise AIResponseError(
                f"Invalid AI performance response: {error}"
            ) from error


performance_analysis_service = PerformanceAnalysisService()
