
from unittest.mock import patch

import pytest

from app.services.recommendation_service import (
    recommendation_service
)


def test_recommendations_success():

    exam_analysis = {
        "result": "Partially Correct",
        "answer_score": 50,
        "correct_points": [
            "Correctly explained INNER JOIN"
        ],
        "mistakes": [
            "Did not explain LEFT JOIN"
        ],
        "suggested_improvement": (
            "Review SQL JOIN operations"
        )
    }

    with patch(
        "app.services.recommendation_service.gemini_service.generate_response",
        return_value="Review LEFT JOIN and solve SQL exercises."
    ):

        result = recommendation_service.generate_recommendations(
            exam_analysis
        )

    assert isinstance(result, str)
    assert "LEFT JOIN" in result


def test_empty_exam_analysis():

    with pytest.raises(ValueError):

        recommendation_service.generate_recommendations({})


def test_empty_gemini_response():

    exam_analysis = {
        "answer_score": 50,
        "mistakes": ["Missing explanation"]
    }

    with patch(
        "app.services.recommendation_service.gemini_service.generate_response",
        return_value=""
    ):

        with pytest.raises(ValueError):

            recommendation_service.generate_recommendations(
                exam_analysis
            )