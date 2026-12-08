import json
from unittest.mock import patch

from docx import Document
from fastapi.testclient import TestClient

from app.core.exceptions import AIProviderError, ConfigurationError
from app.main import app

client = TestClient(app)


def test_health_endpoint_returns_safe_config_without_secrets(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticHealthSecret123456")
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "techbridge-ai"
    assert "AIzaSySyntheticHealthSecret123456" not in json.dumps(body)


def test_rag_ingest_and_chatbot_endpoints_offline(monkeypatch, tmp_path):
    doc_path = tmp_path / "sql_api.docx"
    doc = Document()
    doc.add_paragraph("SQL LEFT JOIN returns all rows from the left table and NULL on right mismatch.")
    doc.save(doc_path)

    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embeddings",
        lambda texts: [[0.4, 0.5, 0.6] for _ in texts],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.4, 0.5, 0.6],
    )

    ingest_resp = client.post(
        "/api/v1/rag/ingest",
        json={
            "file_path": str(doc_path),
            "course_id": "api_sql_101",
            "document_id": "sql_api_doc",
            "instructor_id": "inst_api",
        },
    )
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["status"] == "success"

    with patch(
        "app.services.chatbot_service.gemini_service.generate_for_task",
        return_value="LEFT JOIN keeps all left-table rows and puts NULL when no right match exists. [Reference 1]",
    ):
        chat_resp = client.post(
            "/api/v1/chatbot/ask",
            json={"question": "What does LEFT JOIN return?", "course_id": "api_sql_101"},
        )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert chat_body["status"] == "success"
    assert chat_body["abstained"] is False


def test_exam_code_review_performance_and_recommendation_endpoints():
    exam_ai = {
        "result": "Correct",
        "answer_score": 92,
        "evaluation_confidence": 90,
        "correct_points": ["Defines INNER JOIN accurately."],
        "mistakes": [],
        "correct_answer": "INNER JOIN returns matching rows.",
        "explanation": "Accurate.",
        "suggested_improvement": "None.",
        "criterion_scores": [],
    }
    with patch(
        "app.services.exam_analysis_service.gemini_service.generate_for_task",
        return_value=json.dumps(exam_ai),
    ):
        exam_resp = client.post(
            "/api/v1/exam/analyze",
            json={
                "question": "What is INNER JOIN?",
                "student_answer": "Returns matching rows from both tables.",
                "reference_answer": "INNER JOIN returns matching rows.",
            },
        )
    assert exam_resp.status_code == 200
    assert exam_resp.json()["analysis"]["answer_score"] == 92

    code_ai = {
        "detected_language": "Python",
        "overall_assessment": "syntax_invalid",
        "summary": "Missing colon on line 1.",
        "findings": [],
        "suggested_improvements": ["Add colon after def f(x)."],
    }
    with patch(
        "app.services.code_review_service.gemini_service.generate_for_task",
        return_value=json.dumps(code_ai),
    ):
        cr_resp = client.post(
            "/api/v1/code-review/analyze",
            json={"code": "def f(x)\n    return x\n", "language": "Python"},
        )
    assert cr_resp.status_code == 200
    assert cr_resp.json()["status"] == "syntax_error_detected"

    perf_ai = {
        "student_id": "anon_api_01",
        "overall_performance": "Good",
        "average_score": 80.0,
        "strengths": ["Python"],
        "weaknesses": [],
        "recurring_issues": [],
        "progress": "Improving",
        "recommendations": ["Keep practicing."],
        "summary": "Solid improvement.",
    }
    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_for_task",
        return_value=json.dumps(perf_ai),
    ):
        perf_resp = client.post(
            "/api/v1/performance/analyze",
            json={
                "student_id": "anon_api_01",
                "grades": [{"subject": "Python", "score": 80, "max_score": 100}],
                "previous_performance": {"average_score": 70},
            },
        )
    assert perf_resp.status_code == 200
    assert perf_resp.json()["metrics"]["progress"] == "Improving"

    rec_ai = {
        "weak_topics": ["LEFT JOIN"],
        "suggested_exercises": ["Solve 3 join tasks"],
        "revision_topics": ["SQL JOINs"],
        "next_steps": ["Review lecture 4"],
        "summary": "Practice LEFT JOIN.",
        "limitations": [],
    }
    with patch(
        "app.services.recommendation_service.gemini_service.generate_for_task",
        return_value=json.dumps(rec_ai),
    ):
        rec_resp = client.post(
            "/api/v1/recommendations/generate",
            json={"exam_analysis": {"answer_score": 60, "mistakes": ["Missed LEFT JOIN"]}},
        )
    assert rec_resp.status_code == 200
    assert rec_resp.json()["status"] == "success"


def test_api_error_mapping_for_validation_not_found_config_and_provider():
    missing_file = client.post(
        "/api/v1/rag/ingest",
        json={
            "file_path": "does_not_exist.pdf",
            "course_id": "c1",
            "document_id": "d1",
            "instructor_id": "i1",
        },
    )
    assert missing_file.status_code == 404

    invalid_grade = client.post(
        "/api/v1/performance/analyze",
        json={
            "student_id": "s1",
            "grades": [{"subject": "Python", "score": 120, "max_score": 100}],
        },
    )
    assert invalid_grade.status_code == 400

    with patch(
        "app.services.exam_analysis_service.gemini_service.generate_for_task",
        side_effect=ConfigurationError("GEMINI_API_KEY is missing."),
    ):
        cfg_err = client.post(
            "/api/v1/exam/analyze",
            json={"question": "Q?", "student_answer": "A"},
        )
    assert cfg_err.status_code == 503

    with patch(
        "app.services.chatbot_service.rag_pipeline.retrieve_context",
        return_value={
            "question": "What is SQL?",
            "course_id": "c1",
            "context": ["SQL queries relational databases."],
            "sources": [{"document_id": "d1", "file_name": "a.docx", "chunk_index": 0}],
            "signals": [{"dense_distance": 0.1, "lexical_bm25_score": 2.0, "method_agreement": True}],
        },
    ), patch(
        "app.services.chatbot_service.gemini_service.generate_for_task",
        side_effect=AIProviderError("Upstream 503"),
    ):
        prov_err = client.post(
            "/api/v1/chatbot/ask",
            json={"question": "What is SQL?", "course_id": "c1"},
        )
    assert prov_err.status_code == 502
