
import pytest
from docx import Document

from app.rag.rag_pipeline import rag_pipeline
from app.services.exam_analysis_service import (
    exam_analysis_service
)


@pytest.mark.live
def test_exam_analysis_with_rag(tmp_path):

    # 1. Create a course document in isolated temporary directory
    test_file = tmp_path / "sql_exam_reference.docx"

    document = Document()

    document.add_paragraph(
        "SQL JOIN operations combine data from "
        "multiple relational database tables. "
        "INNER JOIN returns only rows where "
        "matching values exist in both tables. "
        "LEFT JOIN returns all rows from the "
        "left table and matching rows from the "
        "right table. If no matching row exists "
        "in the right table, NULL values are returned."
    )

    document.save(test_file)

    # 2. Ingest document into RAG
    ingestion_result = rag_pipeline.ingest_document(
        file_path=str(test_file),
        course_id="exam_rag_test_course",
        document_id="sql_exam_reference",
        instructor_id="test_instructor"
    )

    assert ingestion_result["status"] == "success"

    # 3. Analyze student answer using RAG
    result = exam_analysis_service.analyze_answer(

        question=(
            "Explain the difference between "
            "INNER JOIN and LEFT JOIN in SQL."
        ),

        student_answer=(
            "INNER JOIN returns matching rows "
            "from both tables."
        ),

        course_id="exam_rag_test_course"
    )

    # 4. Display results
    print("\n===== EXAM ANALYSIS WITH RAG =====")

    print("\nAnalysis:")
    print(result["analysis"])

    print("\nRetrieved Sources:")
    print(result["sources"])

    # 5. Assertions
    assert result["status"] == "success"

    assert len(result["analysis"]) > 0

    assert len(result["sources"]) > 0

    assert any(
        source["document_id"] == "sql_exam_reference"
        for source in result["sources"]
    )

    assert 0 <= result["analysis"]["answer_score"] <= 100