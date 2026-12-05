
import json
from unittest.mock import patch

import pytest

from app.services.performance_analysis_service import (
    performance_analysis_service
)


@pytest.fixture
def sample_data():
    return {
        "student_id": "STU001",
        "grades": [
            {
                "subject": "Database",
                "score": 65,
                "max_score": 100
            },
            {
                "subject": "Python",
                "score": 90,
                "max_score": 100
            }
        ],
        "submissions": [
            {
                "assignment": "SQL Assignment",
                "status": "submitted",
                "score": 65
            }
        ],
        "recurring_errors": [
            "SQL JOIN"
        ],
        "previous_performance": {
            "average_score": 55
        }
    }


@pytest.fixture
def valid_ai_response():
    return {
        "student_id": "STU001",
        "overall_performance": "Good",
        "average_score": 77.5,
        "strengths": [
            "Good Python performance"
        ],
        "weaknesses": [
            "SQL needs improvement"
        ],
        "recurring_issues": [
            "SQL JOIN"
        ],
        "progress": "Improving",
        "recommendations": [
            "Practice SQL JOIN exercises"
        ],
        "summary": "The student shows improvement."
    }


def test_performance_analysis_success(
    sample_data,
    valid_ai_response
):

    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_response"
    ) as mock_gemini:

        mock_gemini.return_value = json.dumps(
            valid_ai_response
        )

        result = (
            performance_analysis_service.analyze_performance(
                sample_data
            )
        )

        assert result["status"] == "success"

        analysis = result["analysis"]

        assert analysis["student_id"] == "STU001"
        assert analysis["average_score"] == 77.5
        assert analysis["progress"] == "Improving"


def test_empty_performance_data():

    with pytest.raises(ValueError):

        performance_analysis_service.analyze_performance(
            {
                "student_id": "STU001"
            }
        )


def test_invalid_grade():

    data = {
        "student_id": "STU001",
        "grades": [
            {
                "subject": "Python",
                "score": 110,
                "max_score": 100
            }
        ]
    }

    with pytest.raises(ValueError):

        performance_analysis_service.analyze_performance(
            data
        )


def test_empty_gemini_response(sample_data):

    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_response"
    ) as mock_gemini:

        mock_gemini.return_value = ""

        with pytest.raises(ValueError):

            performance_analysis_service.analyze_performance(
                sample_data
            )


def test_invalid_ai_json(sample_data):

    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_response"
    ) as mock_gemini:

        mock_gemini.return_value = "Invalid JSON"

        with pytest.raises(ValueError):

            performance_analysis_service.analyze_performance(
                sample_data
            )


def test_invalid_ai_result(sample_data):

    invalid_response = {
        "student_id": "STU001",
        "overall_performance": "Very Bad",
        "average_score": 77.5,
        "strengths": [],
        "weaknesses": [],
        "recurring_issues": [],
        "progress": "Unknown",
        "recommendations": [],
        "summary": "Test"
    }

    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_response"
    ) as mock_gemini:

        mock_gemini.return_value = json.dumps(
            invalid_response
        )

        with pytest.raises(ValueError):

            performance_analysis_service.analyze_performance(
                sample_data
            )