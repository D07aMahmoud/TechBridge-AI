import json
from unittest.mock import patch

import pytest

from app.core.exceptions import AIResponseError
from app.schemas.performance_schema import PerformanceAnalysisInput
from app.services.performance_analysis_service import (
    performance_analysis_service,
)
from app.services.performance_metrics import compute_deterministic_metrics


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


def test_deterministic_metrics_per_subject_submissions_and_error_counts():
    payload = PerformanceAnalysisInput(
        student_id="STU002",
        grades=[
            {"subject": "Python", "score": 18, "max_score": 20},
            {"subject": "python", "score": 40, "max_score": 50},
            {"subject": "SQL", "score": 30, "max_score": 50},
        ],
        submissions=[
            {"assignment": "HW1", "status": "submitted", "score": 18},
            {"assignment": "HW2", "status": "graded", "score": 40},
            {"assignment": "HW3", "status": "missing"},
        ],
        recurring_errors=["SQL JOIN", "sql join", "  ", "Null Handling"],
        previous_performance={"average_score": 76.0},
    )

    metrics = compute_deterministic_metrics(payload)

    # (90 + 80 + 60) / 3 = 76.67
    assert metrics.average_score == 76.67
    assert metrics.overall_performance == "Good"
    assert metrics.score_delta == 0.67
    assert metrics.progress == "Stable"
    assert len(metrics.subject_summaries) == 2
    python_summary = next(s for s in metrics.subject_summaries if s.subject == "Python")
    assert python_summary.grade_count == 2
    assert python_summary.average_percentage == 85.0
    assert python_summary.min_percentage == 80.0
    assert python_summary.max_percentage == 90.0
    assert metrics.submission_summary.recorded_count == 3
    assert metrics.submission_summary.completed_count == 2
    assert metrics.submission_summary.incomplete_count == 1
    assert metrics.submission_summary.completion_rate_pct == 66.67
    assert metrics.recurring_error_counts == {"SQL JOIN": 2, "Null Handling": 1}


@pytest.mark.parametrize(
    ("current_score", "prev_score", "expected_delta", "expected_progress", "expected_band"),
    [
        (92.0, 85.0, 7.0, "Improving", "Excellent"),
        (70.0, 78.0, -8.0, "Declining", "Average"),
        (55.0, 56.0, -1.0, "Stable", "Needs Improvement"),
        (80.0, None, None, "Unknown", "Good"),
        (80.0, 120.0, None, "Unknown", "Good"),
    ],
)
def test_progress_and_band_classifications(
    current_score,
    prev_score,
    expected_delta,
    expected_progress,
    expected_band,
):
    payload = PerformanceAnalysisInput(
        student_id="STU_PARAM",
        grades=[{"subject": "CS", "score": current_score, "max_score": 100}],
        previous_performance=(
            {"average_score": prev_score} if prev_score is not None else None
        ),
    )
    metrics = compute_deterministic_metrics(payload)

    assert metrics.score_delta == expected_delta
    assert metrics.progress == expected_progress
    assert metrics.overall_performance == expected_band


def test_missing_grades_with_submissions_only_sets_insufficient_data():
    data = {
        "student_id": "STU_NO_GRADES",
        "submissions": [
            {"assignment": "Lab 1", "status": "submitted"},
            {"assignment": "Lab 2", "status": "unknown_custom_status"},
        ],
        "previous_performance": {"average_score": 70.0},
    }
    ai_payload = {
        "student_id": "STU_NO_GRADES",
        "overall_performance": "Insufficient Data",
        "average_score": None,
        "strengths": ["Submitted Lab 1"],
        "weaknesses": [],
        "recurring_issues": [],
        "progress": "Unknown",
        "recommendations": ["Complete remaining graded assessments."],
        "summary": "Insufficient graded records for numeric average.",
    }

    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_response",
        return_value=json.dumps(ai_payload),
    ):
        result = performance_analysis_service.analyze_performance(data)

    assert result["analysis"]["average_score"] is None
    assert result["analysis"]["overall_performance"] == "Insufficient Data"
    assert result["analysis"]["progress"] == "Unknown"
    assert result["metrics"]["submission_summary"]["completion_rate_pct"] is None


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"student_id": "   ", "grades": [{"subject": "SQL", "score": 50, "max_score": 100}]},
        {"student_id": "STU1", "grades": [{"subject": "SQL", "score": 50, "max_score": 0}]},
        {"student_id": "STU1", "grades": [{"subject": "   ", "score": 50, "max_score": 100}]},
        {"student_id": "STU1", "grades": [{"subject": "SQL", "score": float("nan"), "max_score": 100}]},
        {"student_id": "STU1", "grades": [{"subject": "SQL", "score": 50, "max_score": float("inf")}]},
    ],
)
def test_invalid_inputs_and_zero_denominators_rejected(bad_payload):
    with pytest.raises(ValueError):
        performance_analysis_service.analyze_performance(bad_payload)


def test_prompt_receives_verified_deterministic_metrics(sample_data, valid_ai_response):
    captured_prompts: list[str] = []

    def fake_generate(prompt: str) -> str:
        captured_prompts.append(prompt)
        return json.dumps(valid_ai_response)

    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_response",
        side_effect=fake_generate,
    ):
        result = performance_analysis_service.analyze_performance(sample_data)

    assert len(captured_prompts) == 1
    assert "VERIFIED DETERMINISTIC METRICS" in captured_prompts[0]
    assert '"average_score": 77.5' in captured_prompts[0]
    assert '"score_delta": 22.5' in captured_prompts[0]
    assert result["metrics"]["average_score"] == 77.5


@pytest.mark.parametrize(
    "field_override",
    [
        {"student_id": "OTHER_STUDENT"},
        {"average_score": 95.0},
        {"average_score": None},
        {"progress": "Declining"},
        {"overall_performance": "Excellent"},
    ],
)
def test_contradictory_llm_output_raises_ai_response_error(
    sample_data,
    valid_ai_response,
    field_override,
):
    bad_ai = {**valid_ai_response, **field_override}

    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_response",
        return_value=json.dumps(bad_ai),
    ):
        with pytest.raises(AIResponseError):
            performance_analysis_service.analyze_performance(sample_data)


def test_fabricated_average_when_grades_missing_raises_ai_response_error():
    data = {
        "student_id": "STU_ONLY_ERR",
        "recurring_errors": ["Syntax error"],
    }
    bad_ai = {
        "student_id": "STU_ONLY_ERR",
        "overall_performance": "Insufficient Data",
        "average_score": 80.0,
        "strengths": [],
        "weaknesses": [],
        "recurring_issues": ["Syntax error"],
        "progress": "Unknown",
        "recommendations": [],
        "summary": "Summary",
    }

    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_response",
        return_value=json.dumps(bad_ai),
    ):
        with pytest.raises(AIResponseError):
            performance_analysis_service.analyze_performance(data)


def test_non_object_json_from_llm_raises_ai_response_error(sample_data):
    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_response",
        return_value=json.dumps(["not", "an", "object"]),
    ):
        with pytest.raises(AIResponseError):
            performance_analysis_service.analyze_performance(sample_data)
