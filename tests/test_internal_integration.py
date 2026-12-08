import json
from unittest.mock import patch

from docx import Document
import pytest

from app.core.exceptions import AIProviderError, AIResponseError
from app.rag.rag_pipeline import rag_pipeline
from app.services.chatbot_service import chatbot_service
from app.services.code_review_service import code_review_service
from app.services.exam_analysis_service import exam_analysis_service
from app.services.gemini_service import gemini_service
from app.services.llm_provider import LLMResponse, ProviderCapabilities
from app.services.llm_router import LLMRouter
from app.services.performance_analysis_service import performance_analysis_service
from app.services.provider_registry import ProviderRegistry
from app.services.recommendation_service import recommendation_service


class _FakeProvider:
    def __init__(self, name: str, model: str, handler):
        self.name = name
        self.model = model
        self.capabilities = ProviderCapabilities(
            supports_json_mode=True,
            supports_system_prompt=True,
            is_local=(name == "ollama"),
        )
        self._handler = handler

    def generate(self, request):
        text = self._handler(request)
        return LLMResponse(text=text, provider=self.name, model=self.model)

    def generate_response(self, prompt: str) -> str:
        return self.generate(prompt)


def test_exam_assessment_flows_into_performance_analysis_and_validates_malformed():
    exam_llm_payload = {
        "result": "Partially Correct",
        "answer_score": 55,
        "evaluation_confidence": 75,
        "correct_points": ["Mentioned INNER JOIN."],
        "mistakes": ["Confused LEFT JOIN NULL behavior."],
        "correct_answer": "LEFT JOIN keeps unmatched left rows as NULL on right.",
        "explanation": "Incomplete explanation.",
        "suggested_improvement": "Practice LEFT JOIN edge cases.",
        "criterion_scores": [],
    }
    with patch(
        "app.services.exam_analysis_service.gemini_service.generate_for_task",
        return_value=json.dumps(exam_llm_payload),
    ):
        exam_output = exam_analysis_service.analyze_answer(
            question="Explain INNER JOIN vs LEFT JOIN",
            student_answer="INNER JOIN matches rows; LEFT JOIN does the same.",
            reference_answer="INNER JOIN keeps matches; LEFT JOIN preserves all left rows.",
        )

    exam_output["subject"] = "SQL Databases"

    captured_prompts: list[str] = []

    def fake_perf_llm(prompt: str, **kwargs) -> str:
        captured_prompts.append(prompt)
        return json.dumps({
            "student_id": "stu_int_01",
            "overall_performance": "Needs Improvement",
            "average_score": 55.0,
            "strengths": ["Basic INNER JOIN recall"],
            "weaknesses": ["LEFT JOIN NULL preservation"],
            "recurring_issues": ["Confused LEFT JOIN NULL behavior."],
            "progress": "Unknown",
            "recommendations": ["Review LEFT JOIN course slides"],
            "summary": "Student scored 55 on SQL exam assessment.",
        })

    with patch(
        "app.services.performance_analysis_service.gemini_service.generate_for_task",
        side_effect=fake_perf_llm,
    ):
        perf_output = performance_analysis_service.analyze_performance({
            "student_id": "stu_int_01",
            "exam_assessments": [exam_output],
        })

    assert perf_output["status"] == "success"
    assert perf_output["metrics"]["average_score"] == 55.0
    assert perf_output["metrics"]["overall_performance"] == "Needs Improvement"
    assert perf_output["metrics"]["assessment_summary"]["recorded_count"] == 1
    assert perf_output["metrics"]["assessment_summary"]["scored_count"] == 1
    assert "Confused LEFT JOIN NULL behavior." in perf_output["metrics"]["assessment_summary"]["extracted_mistakes"]
    assert "SQL Databases" in perf_output["metrics"]["subject_summaries"][0]["subject"]
    assert "assessment_summary" in captured_prompts[0]

    # Insufficient_evidence assessments must NOT fabricate numeric average scores
    with pytest.raises(AIResponseError, match="fabricated an average_score"):
        with patch(
            "app.services.performance_analysis_service.gemini_service.generate_for_task",
            return_value=json.dumps({
                "student_id": "stu_int_02",
                "overall_performance": "Insufficient Data",
                "average_score": 80.0,
                "strengths": [],
                "weaknesses": [],
                "recurring_issues": [],
                "progress": "Unknown",
                "recommendations": [],
                "summary": "Invalid average fabrication.",
            }),
        ):
            performance_analysis_service.analyze_performance({
                "student_id": "stu_int_02",
                "exam_assessments": [
                    {"status": "insufficient_evidence", "answer_score": None, "mistakes": ["Unclear"]}
                ],
            })

    # Malformed non-dict or out-of-range assessment payload rejected cleanly
    with pytest.raises(ValueError, match="Invalid performance data"):
        performance_analysis_service.analyze_performance({
            "student_id": "stu_int_03",
            "exam_assessments": [{"answer_score": 150}],
        })


def test_recommendation_integrates_exam_performance_and_rag_and_degrades_gracefully(monkeypatch, tmp_path):
    course_doc = tmp_path / "sql_joins_notes.docx"
    doc = Document()
    doc.add_paragraph(
        "SQL LEFT JOIN returns all records from the left table and matched records "
        "from the right table, yielding NULL when no match exists."
    )
    doc.save(course_doc)

    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embeddings",
        lambda texts: [[0.6, 0.4, 0.2] for _ in texts],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.6, 0.4, 0.2],
    )
    rag_pipeline.ingest_document(
        file_path=str(course_doc),
        course_id="db_int_101",
        document_id="sql_joins_lecture",
        instructor_id="inst_int",
    )

    exam_envelope = {
        "status": "success",
        "subject": "SQL Joins",
        "analysis": {
            "result": "Partially Correct",
            "answer_score": 45,
            "evaluation_confidence": 70,
            "correct_points": ["Knows INNER JOIN"],
            "mistakes": ["Missed NULL behavior in LEFT JOIN"],
            "correct_answer": "LEFT JOIN keeps unmatched left rows with NULL.",
            "explanation": "Incomplete LEFT JOIN rule.",
            "suggested_improvement": "Review LEFT JOIN lecture.",
            "criterion_scores": [],
        },
        "assessment_reliability": {"human_review_recommended": True},
    }
    perf_envelope = {
        "status": "success",
        "analysis": {
            "student_id": "stu_rec_01",
            "overall_performance": "Needs Improvement",
            "average_score": 45.0,
            "strengths": ["Basic SELECT"],
            "weaknesses": ["LEFT JOIN semantics"],
            "recurring_issues": ["NULL mismatch handling"],
            "progress": "Unknown",
            "recommendations": ["Practice outer joins"],
            "summary": "Needs practice on outer joins.",
        },
        "metrics": {
            "student_id": "stu_rec_01",
            "average_score": 45.0,
            "overall_performance": "Needs Improvement",
            "progress": "Unknown",
            "subject_summaries": [
                {"subject": "SQL Joins", "performance_band": "Needs Improvement", "average_percentage": 45.0}
            ],
            "recurring_error_counts": {"NULL mismatch handling": 2},
            "data_quality_notes": [],
        },
    }

    captured_prompts: list[str] = []

    def fake_rec_llm(prompt: str, **kwargs) -> str:
        captured_prompts.append(prompt)
        return json.dumps({
            "weak_topics": ["LEFT JOIN semantics"],
            "suggested_exercises": ["Complete LEFT JOIN NULL exercises citing [Reference 1]."],
            "revision_topics": ["SQL outer joins"],
            "next_steps": ["Read [Reference 1] section on NULL unmatched rows."],
            "summary": "Review LEFT JOIN NULL behavior using [Reference 1].",
            "limitations": [],
        })

    with patch(
        "app.services.recommendation_service.gemini_service.generate_for_task",
        side_effect=fake_rec_llm,
    ):
        result = recommendation_service.generate_personalized_recommendations(
            exam_analysis=exam_envelope,
            performance_analysis=perf_envelope,
            course_id="db_int_101",
        )

    assert result["status"] == "success"
    assert result["evidence_summary"]["has_exam_assessment"] is True
    assert result["evidence_summary"]["has_performance_analysis"] is True
    assert result["evidence_summary"]["rag_status"] in ("sufficient_context", "partial_context")
    assert result["evidence_summary"]["retrieved_reference_count"] == 1
    assert result["evidence_summary"]["human_review_recommended"] is True
    assert result["sources"][0]["document_id"] == "sql_joins_lecture"
    assert "Reference 1:" in captured_prompts[0]
    assert "NULL mismatch handling" in result["evidence_summary"]["weak_signals_extracted"]

    # When RAG has no materials for a course, sources must be empty and hallucinations rejected
    with patch(
        "app.services.recommendation_service.gemini_service.generate_for_task",
        return_value=json.dumps({
            "weak_topics": ["LEFT JOIN"],
            "suggested_exercises": ["Read [Reference 1]."],
            "revision_topics": [],
            "next_steps": [],
            "summary": "Invented citation [Reference 1].",
            "limitations": [],
        }),
    ):
        with pytest.raises(AIResponseError, match="non-existent course reference"):
            recommendation_service.generate_personalized_recommendations(
                performance_analysis=perf_envelope,
                course_id="empty_course_xyz",
            )

    # Graceful degradation when RAG fails and exam_analysis is omitted
    with patch(
        "app.services.recommendation_service.rag_pipeline.retrieve_context_with_signals",
        side_effect=RuntimeError("Vector index offline"),
    ), patch(
        "app.services.recommendation_service.gemini_service.generate_for_task",
        return_value=json.dumps({
            "weak_topics": ["LEFT JOIN semantics"],
            "suggested_exercises": ["Solve outer join drills."],
            "revision_topics": ["SQL Joins"],
            "next_steps": ["Review notes manually."],
            "summary": "Practice outer join drills.",
            "limitations": [],
        }),
    ):
        degraded = recommendation_service.generate_personalized_recommendations(
            performance_analysis=perf_envelope,
            course_id="db_int_101",
        )
    assert degraded["sources"] == []
    assert degraded["evidence_summary"]["rag_status"] == "retrieval_error"
    assert degraded["evidence_summary"]["has_exam_assessment"] is False
    assert any("retrieval failed" in lim.lower() for lim in degraded["limitations"])

    # Empty / malformed inputs rejected without fabrication
    with pytest.raises(ValueError, match="At least one"):
        recommendation_service.generate_personalized_recommendations()
    with pytest.raises(ValueError, match="non-empty dictionary"):
        recommendation_service.generate_personalized_recommendations(performance_analysis={})


def test_router_fallback_preserves_chatbot_grounding_and_code_review_guardrails(monkeypatch, tmp_path):
    # Wire router with failing Gemini -> working fallback provider
    registry = ProviderRegistry()

    def failing_gemini(req):
        raise AIProviderError("Gemini 503 overloaded")

    registry.register_instance(
        "gemini",
        _FakeProvider("gemini", "gemini-2.5-flash", failing_gemini),
    )

    doc_path = tmp_path / "fallback_chat.docx"
    doc = Document()
    doc.add_paragraph("SQL INNER JOIN returns rows where join keys match in both tables.")
    doc.save(doc_path)
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embeddings",
        lambda texts: [[0.5, 0.5, 0.1] for _ in texts],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.5, 0.5, 0.1],
    )
    rag_pipeline.ingest_document(str(doc_path), "c_fb", "d_fb", "inst_fb")

    # 1. Chatbot fallback returning invalid [Reference 99] must STILL trigger abstention
    registry.register_instance(
        "groq",
        _FakeProvider(
            "groq",
            "llama-3.3-70b-versatile",
            lambda req: "INNER JOIN matches keys in both tables [Reference 99].",
        ),
    )
    router = LLMRouter(registry=registry)
    monkeypatch.setattr(gemini_service, "router", router)

    bad_chat = chatbot_service.ask_question("What does INNER JOIN return?", "c_fb")
    assert bad_chat["status"] == "ungrounded_abstained"
    assert bad_chat["abstained"] is True
    assert gemini_service.last_response.provider == "groq"

    # Grounded fallback succeeds with verified sources
    registry.register_instance(
        "groq",
        _FakeProvider(
            "groq",
            "llama-3.3-70b-versatile",
            lambda req: "INNER JOIN returns rows where join keys match in both tables [Reference 1].",
        ),
    )
    good_chat = chatbot_service.ask_question("What does INNER JOIN return?", "c_fb")
    assert good_chat["status"] == "success"
    assert good_chat["abstained"] is False
    assert good_chat["sources"][0]["document_id"] == "d_fb"

    # 2. Code review fallback returning contradictory JSON (claiming 'correct' on SyntaxError) must STILL reject
    registry.register_instance(
        "openai",
        _FakeProvider(
            "openai",
            "gpt-4o-mini",
            lambda req: json.dumps({
                "detected_language": "Python",
                "overall_assessment": "correct",
                "summary": "Looks fine",
                "findings": [],
                "suggested_improvements": [],
            }),
        ),
    )
    with pytest.raises(AIResponseError, match="contradict|deterministic syntax error"):
        code_review_service.review_code_structured(
            code="def broken(\n    return 1\n",
            language="Python",
        )
    assert gemini_service.last_response.provider == "openai"

    # And with fallback_on_ai_error=True, returns static syntax error safely
    static_fb = code_review_service.review_code_structured(
        code="def broken(\n    return 1\n",
        language="Python",
        fallback_on_ai_error=True,
    )
    assert static_fb["status"] == "ai_unavailable_static_only"
    assert static_fb["syntax_valid"] is False


def test_exam_performance_and_recommendation_all_route_through_llm_router_fallback(monkeypatch):
    registry = ProviderRegistry()
    registry.register_instance(
        "gemini",
        _FakeProvider(
            "gemini",
            "gemini-3.8-flash",
            lambda req: (_ for _ in ()).throw(AIProviderError("Gemini 503 UNAVAILABLE", status_code=503, retryable=True)),
        ),
    )

    def multi_task_ollama(req):
        if req.task_type == "exam_analysis":
            return json.dumps({
                "result": "Partially Correct",
                "answer_score": 60,
                "evaluation_confidence": 70,
                "correct_points": ["Knows SELECT"],
                "mistakes": ["Missed WHERE filtering"],
                "correct_answer": "SELECT chooses columns; WHERE filters rows.",
                "explanation": "Partial SQL definition.",
                "suggested_improvement": "Review WHERE clause.",
                "criterion_scores": [],
            })
        if req.task_type == "performance_analysis":
            return json.dumps({
                "student_id": "stu_chain_01",
                "overall_performance": "Average",
                "average_score": 60.0,
                "strengths": ["SELECT syntax"],
                "weaknesses": ["WHERE clause filtering"],
                "recurring_issues": ["Missed WHERE filtering"],
                "progress": "Unknown",
                "recommendations": ["Review WHERE examples"],
                "summary": "Verified 60.0 average from exam assessment.",
            })
        return json.dumps({
            "weak_topics": ["WHERE clause filtering"],
            "suggested_exercises": ["Write 5 SELECT WHERE queries"],
            "revision_topics": ["SQL filtering"],
            "next_steps": ["Review lecture 2"],
            "summary": "Practice WHERE filtering.",
            "limitations": [],
        })

    registry.register_instance(
        "ollama",
        _FakeProvider("ollama", "llama3.1", multi_task_ollama),
    )
    router = LLMRouter(registry=registry, max_transient_retries=1)
    monkeypatch.setattr(gemini_service, "router", router)

    exam_out = exam_analysis_service.analyze_answer(
        question="Explain SQL SELECT and WHERE",
        student_answer="SELECT gets columns.",
        reference_answer="SELECT chooses columns and WHERE filters rows.",
    )
    assert gemini_service.last_response.provider == "ollama"
    assert exam_out["analysis"]["answer_score"] == 60

    exam_out["subject"] = "SQL Basics"
    perf_out = performance_analysis_service.analyze_performance({
        "student_id": "stu_chain_01",
        "exam_assessments": [exam_out],
    })
    assert gemini_service.last_response.provider == "ollama"
    assert perf_out["metrics"]["average_score"] == 60.0
    assert perf_out["metrics"]["overall_performance"] == "Average"

    rec_out = recommendation_service.generate_personalized_recommendations(
        exam_analysis=exam_out,
        performance_analysis=perf_out,
    )
    assert gemini_service.last_response.provider == "ollama"
    assert rec_out["status"] == "success"
    assert rec_out["evidence_summary"]["has_exam_assessment"] is True
    assert rec_out["evidence_summary"]["has_performance_analysis"] is True