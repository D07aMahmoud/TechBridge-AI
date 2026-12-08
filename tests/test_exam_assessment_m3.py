import json
from unittest.mock import patch

import pytest

from app.core.exceptions import AIProviderError, AIResponseError
from app.services.exam_analysis_service import exam_analysis_service
from app.services.exam_assessment_guardrails import prepare_rubric


def _valid_exam_payload(**overrides) -> dict:
    base = {
        "result": "Correct",
        "answer_score": 90,
        "evaluation_confidence": 85,
        "correct_points": ["Accurate explanation"],
        "mistakes": [],
        "correct_answer": "Expected answer",
        "explanation": "Clear explanation",
        "suggested_improvement": "None",
        "criterion_scores": [],
    }
    base.update(overrides)
    return base


def test_rubric_validation_and_normalization():
    criteria = prepare_rubric(
        [
            {"name": "Definition", "max_points": 4},
            {"name": "Example", "max_points": 6},
        ],
        max_score=10.0,
    )
    assert sum(c.max_points for c in criteria) == pytest.approx(10.0)

    normalized = prepare_rubric(
        [
            {"name": "A", "weight": 2},
            {"name": "B", "weight": 3},
        ],
        max_score=25.0,
        normalize_rubric=True,
    )
    assert normalized[0].max_points == 10.0
    assert normalized[1].max_points == 15.0

    with pytest.raises(ValueError):
        prepare_rubric([{"name": "A", "max_points": 5}], max_score=10.0)
    with pytest.raises(ValueError):
        prepare_rubric([{"name": "A", "max_points": 5}, {"name": "a", "max_points": 5}], max_score=10.0)
    with pytest.raises(ValueError):
        prepare_rubric([{"name": "A", "max_points": 5}], max_score=0)
    with pytest.raises(ValueError):
        prepare_rubric([{"name": "A", "max_points": 5}], max_score=float("nan"))


def test_rubric_scored_answer_success_and_reconciliation():
    rubric = [
        {"name": "Concept", "max_points": 10},
        {"name": "SQL Syntax", "max_points": 10},
    ]
    llm_json = _valid_exam_payload(
        result="Partially Correct",
        answer_score=75,
        criterion_scores=[
            {"criterion": "Concept", "awarded_points": 8, "max_points": 10, "feedback": "Good"},
            {"criterion": "SQL Syntax", "awarded_points": 7, "max_points": 10, "feedback": "Minor issue"},
        ],
    )

    with patch(
        "app.services.exam_analysis_service.gemini_service.generate_for_task",
        return_value=json.dumps(llm_json),
    ):
        res = exam_analysis_service.analyze_answer(
            question="Explain LEFT JOIN.",
            student_answer="LEFT JOIN keeps left rows and returns NULL on right mismatch.",
            reference_answer="LEFT JOIN returns all left rows and matching right rows.",
            rubric=rubric,
            max_score=20.0,
        )

    assert res["status"] == "success"
    assert res["assessment_reliability"]["raw_score"] == 15.0
    assert res["assessment_reliability"]["max_score"] == 20.0
    assert res["assessment_reliability"]["confidence_calibrated"] is False


@pytest.mark.parametrize(
    "bad_override",
    [
        {"result": "Correct", "answer_score": 40},
        {"result": "Incorrect", "answer_score": 90},
        {"result": "Partially Correct", "answer_score": 20},
        {"correct_points": [], "mistakes": ["Total error"], "result": "Correct", "answer_score": 90},
        {
            "criterion_scores": [
                {"criterion": "Unrequested", "awarded_points": 5, "max_points": 10, "feedback": "x"}
            ]
        },
    ],
)
def test_contradictory_or_invented_exam_output_rejected(bad_override):
    with patch(
        "app.services.exam_analysis_service.gemini_service.generate_for_task",
        return_value=json.dumps(_valid_exam_payload(**bad_override)),
    ):
        with pytest.raises(AIResponseError):
            exam_analysis_service.analyze_answer(
                question="What is a primary key?",
                student_answer="Uniquely identifies each row.",
                reference_answer="Unique row identifier.",
            )


@pytest.mark.parametrize(
    "criterion_override",
    [
        [],
        [
            {"criterion": "Concept", "awarded_points": 10, "max_points": 10, "feedback": "ok"},
            {"criterion": "Invented", "awarded_points": 8, "max_points": 10, "feedback": "bad"},
        ],
        [
            {"criterion": "Concept", "awarded_points": 12, "max_points": 10, "feedback": "over"},
            {"criterion": "SQL Syntax", "awarded_points": 6, "max_points": 10, "feedback": "ok"},
        ],
        [
            {"criterion": "Concept", "awarded_points": 2, "max_points": 10, "feedback": "mismatch"},
            {"criterion": "SQL Syntax", "awarded_points": 2, "max_points": 10, "feedback": "mismatch"},
        ],
    ],
)
def test_rubric_criterion_guardrails_reject_mismatches(criterion_override):
    rubric = [
        {"name": "Concept", "max_points": 10},
        {"name": "SQL Syntax", "max_points": 10},
    ]
    llm_json = _valid_exam_payload(
        result="Correct",
        answer_score=90,
        criterion_scores=criterion_override,
    )

    with patch(
        "app.services.exam_analysis_service.gemini_service.generate_for_task",
        return_value=json.dumps(llm_json),
    ):
        with pytest.raises(AIResponseError):
            exam_analysis_service.analyze_answer(
                question="Explain LEFT JOIN.",
                student_answer="LEFT JOIN keeps left rows.",
                reference_answer="LEFT JOIN keeps all left rows.",
                rubric=rubric,
                max_score=20.0,
            )


@pytest.mark.parametrize(
    "degenerate_answer",
    [
        "I don't know",
        "لا أعرف",
        "What is a primary key in SQL?",
    ],
)
def test_filler_and_question_echo_cannot_be_graded_correct(degenerate_answer):
    with patch(
        "app.services.exam_analysis_service.gemini_service.generate_for_task",
        return_value=json.dumps(_valid_exam_payload(result="Correct", answer_score=90)),
    ):
        with pytest.raises(AIResponseError):
            exam_analysis_service.analyze_answer(
                question="What is a primary key in SQL?",
                student_answer=degenerate_answer,
                reference_answer="Unique row identifier.",
            )


def test_missing_reference_and_missing_course_marks_insufficient_evidence():
    with patch(
        "app.services.exam_analysis_service.gemini_service.generate_for_task",
        return_value=json.dumps(_valid_exam_payload(result="Correct", answer_score=88)),
    ):
        res = exam_analysis_service.analyze_answer(
            question="Explain eventual consistency.",
            student_answer="Replicas converge when writes stop.",
        )

    rel = res["assessment_reliability"]
    assert rel["status"] == "insufficient_evidence"
    assert rel["human_review_recommended"] is True
    assert rel["confidence_calibrated"] is False


def test_arabic_and_mixed_answers_supported_and_retrieval_failure_safe():
    with (
        patch(
            "app.services.exam_analysis_service.rag_pipeline.retrieve_context",
            side_effect=RuntimeError("Chroma timeout"),
        ),
        patch(
            "app.services.exam_analysis_service.gemini_service.generate_for_task",
            return_value=json.dumps(_valid_exam_payload(result="Correct", answer_score=92)),
        ),
    ):
        res = exam_analysis_service.analyze_answer(
            question="متى نستخدم async/await في Python؟",
            student_answer="نستخدم async/await لمهام I/O حتى لا يتوقف الـ event loop.",
            course_id="py_101",
        )

    assert res["status"] == "success"
    assert res["sources"] == []
    assert res["assessment_reliability"]["course_evidence_status"] == "retrieval_error"


def test_provider_timeout_propagates_cleanly():
    with patch(
        "app.services.exam_analysis_service.gemini_service.generate_for_task",
        side_effect=AIProviderError("Provider timeout"),
    ):
        with pytest.raises(AIProviderError):
            exam_analysis_service.analyze_answer(
                question="What is SQL?",
                student_answer="Structured Query Language.",
            )
