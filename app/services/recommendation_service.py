
from app.services.gemini_service import gemini_service


class RecommendationService:
    """
    Generates personalized learning recommendations
    based on student exam analysis.
    """

    def generate_recommendations(
        self,
        exam_analysis: dict
    ) -> str:

        if not exam_analysis:
            raise ValueError(
                "Exam analysis data is required."
            )

        prompt = f"""
You are an educational AI assistant
for TechBridge.

Analyze the student's exam performance
and generate personalized learning recommendations.

EXAM ANALYSIS:

{exam_analysis}

Provide:

1. Weak topics the student should review.
2. Suggested exercises.
3. Recommended revision topics.
4. Practical next steps.

IMPORTANT:
- Base recommendations only on the provided analysis.
- Do not invent student performance data.
- Give clear and actionable advice.
- Use simple educational language.

Return the recommendations in a clear format.
"""

        response = gemini_service.generate_response(
            prompt
        )

        if not response:
            raise ValueError(
                "Failed to generate recommendations."
            )

        return response.strip()


recommendation_service = RecommendationService()