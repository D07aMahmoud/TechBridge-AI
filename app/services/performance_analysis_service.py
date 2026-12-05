
import json

from pydantic import ValidationError

from app.services.gemini_service import gemini_service

from app.schemas.performance_schema import (
    PerformanceAnalysisInput,
    PerformanceAnalysisResult
)


class PerformanceAnalysisService:
    """
    Analyzes student academic performance using Gemini AI.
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
        except ValidationError as error:
            raise ValueError(
                f"Invalid performance data: {error}"
            ) from error

        # 2. Check available data
        if not any([
            student_data.grades,
            student_data.submissions,
            student_data.recurring_errors,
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

        # 4. Prepare student data
        student_information = (
            student_data.model_dump()
        )

        # 5. Calculate average score
        if student_data.grades:
            total_percentage = sum(
                (grade.score / grade.max_score) * 100
                for grade in student_data.grades
            )

            average_score = round(
                total_percentage / len(student_data.grades),
                2
            )
        else:
            average_score = None

        # 6. Prepare AI prompt
        prompt = f"""
You are TechBridge educational AI.

Analyze the student's academic performance.

STUDENT DATA:

{json.dumps(student_information, indent=2)}

CALCULATED AVERAGE SCORE:
{average_score}

IMPORTANT RULES:

1. Use only the provided student data.
2. Never invent grades or submissions.
3. Identify strengths and weaknesses.
4. Analyze recurring errors.
5. Compare previous performance if available.
6. If there is no previous performance,
   progress must be Unknown.
7. If there is insufficient evidence,
   state that clearly.
8. Give practical learning recommendations.
9. Do not assume missing information.

OVERALL PERFORMANCE must be one of:

Excellent, Good, Average,
Needs Improvement, Insufficient Data.

PROGRESS must be one of:

Improving, Declining, Stable, Unknown.

Return ONLY valid JSON using this structure:

{{
    "student_id": "{student_data.student_id}",
    "overall_performance": "Good",
    "average_score": {average_score if average_score is not None else "null"},
    "strengths": [],
    "weaknesses": [],
    "recurring_issues": [],
    "progress": "Unknown",
    "recommendations": [],
    "summary": "Performance summary"
}}

Return valid JSON only.
"""

        # 7. Generate AI analysis
        response = gemini_service.generate_response(
            prompt
        )

        if not response or not response.strip():
            raise ValueError(
                "Failed to generate performance analysis."
            )

        # 8. Parse JSON response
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

            # 9. Validate AI output
            analysis = PerformanceAnalysisResult(
                **result_data
            )

            # 10. Return result
            return {
                "status": "success",
                "analysis": analysis.model_dump()
            }

        except (json.JSONDecodeError, ValidationError) as error:
            raise ValueError(
                f"Invalid AI performance response: {error}"
            ) from error


performance_analysis_service = PerformanceAnalysisService()