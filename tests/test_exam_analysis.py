
import pytest

from app.core.exceptions import AIResponseError
from app.services.exam_analysis_service import (
    exam_analysis_service
)


def test_exam_analysis_success(monkeypatch):

    # Mock Gemini response
    fake_response = """
    {
        "result": "Partially Correct",
        "answer_score": 70,
        "evaluation_confidence": 90,
        "correct_points": [
            "Student understands the purpose of SQL"
        ],
        "mistakes": [
            "Student did not explain SELECT correctly"
        ],
        "correct_answer": "SQL manages relational databases.",
        "explanation": "The answer is partially correct.",
        "suggested_improvement": "Study SQL SELECT statements."
    }
    """

    def fake_generate_response(prompt):
        return fake_response

    monkeypatch.setattr(
        "app.services.exam_analysis_service.gemini_service.generate_response",
        fake_generate_response
    )

    # Execute analysis
    result = exam_analysis_service.analyze_answer(
        question="What is SQL used for?",
        student_answer="SQL is used to manage databases."
    )

    # Assertions
    assert result["status"] == "success"

    analysis = result["analysis"]

    assert analysis["result"] == "Partially Correct"
    assert analysis["answer_score"] == 70
    assert analysis["evaluation_confidence"] == 90

    assert len(analysis["correct_points"]) > 0
    assert len(analysis["mistakes"]) > 0

    assert len(analysis["correct_answer"]) > 0
    assert len(analysis["explanation"]) > 0


def test_empty_question():

    with pytest.raises(ValueError):

        exam_analysis_service.analyze_answer(
            question="",
            student_answer="SQL manages databases."
        )


def test_empty_student_answer():

    with pytest.raises(ValueError):

        exam_analysis_service.analyze_answer(
            question="What is SQL?",
            student_answer=""
        )


def test_invalid_gemini_json(monkeypatch):

    def fake_generate_response(prompt):
        return "This is not valid JSON"

    monkeypatch.setattr(
        "app.services.exam_analysis_service.gemini_service.generate_response",
        fake_generate_response
    )

    with pytest.raises(ValueError):

        exam_analysis_service.analyze_answer(
            question="What is SQL?",
            student_answer="SQL manages databases."
        )


@pytest.mark.parametrize("empty_response", [None, "", "   \n\t  "])
def test_empty_gemini_response_raises_ai_response_error(monkeypatch, empty_response):

    monkeypatch.setattr(
        "app.services.exam_analysis_service.gemini_service.generate_response",
        lambda prompt: empty_response,
    )

    with pytest.raises(AIResponseError) as exc_info:
        exam_analysis_service.analyze_answer(
            question="What is SQL?",
            student_answer="SQL manages databases.",
        )

    assert isinstance(exc_info.value, ValueError)
