
import pytest

from app.services.exam_analysis_service import (
    exam_analysis_service
)


@pytest.mark.live
def test_exam_analysis_with_real_gemini():

    result = exam_analysis_service.analyze_answer(

        question=(
            "What is the difference between "
            "INNER JOIN and LEFT JOIN in SQL?"
        ),

        student_answer=(
            "INNER JOIN returns matching rows "
            "from both tables."
        ),

        reference_answer=(
            "INNER JOIN returns only rows with "
            "matching values in both tables. "
            "LEFT JOIN returns all rows from the "
            "left table and matching rows from "
            "the right table. Unmatched right-side "
            "values appear as NULL."
        )
    )

    print("\n===== EXAM ANALYSIS RESULT =====")

    for key, value in result["analysis"].items():
        print(f"\n{key}:")
        print(value)

    assert result["status"] == "success"

    analysis = result["analysis"]

    assert 0 <= analysis["answer_score"] <= 100

    assert 0 <= analysis["evaluation_confidence"] <= 100

    assert analysis["result"] in [
        "Correct",
        "Partially Correct",
        "Incorrect"
    ]

    assert len(analysis["correct_answer"]) > 0

    assert len(analysis["explanation"]) > 0