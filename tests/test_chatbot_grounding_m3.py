from unittest.mock import patch

from docx import Document
import pytest

from app.core.exceptions import AIProviderError, AIResponseError
from app.rag.rag_pipeline import rag_pipeline
from app.services.chatbot_service import chatbot_service
from app.services.grounding_utils import (
    CHATBOT_RETRIEVAL_POLICY,
    check_response_grounding,
    evaluate_retrieval_evidence,
)


def test_retrieval_relevance_distinguishes_all_evidence_states():
    assert evaluate_retrieval_evidence("What is SQL?", []).evidence_status == "no_context"

    irrelevant = evaluate_retrieval_evidence(
        "How does TLS 1.3 handshake work?",
        ["SQL SELECT queries rows from relational tables."],
        [{"dense_distance": 0.90, "lexical_bm25_score": 0.0, "method_agreement": False}],
    )
    assert irrelevant.evidence_status == "irrelevant_context"

    # Constant dummy embedding (distance == 0.0) with 0 lexical match must NOT pass as paraphrase
    dummy_vec_irrelevant = evaluate_retrieval_evidence(
        "Capital of Mars?",
        ["SQL SELECT queries rows from relational tables."],
        [{"dense_distance": 0.0, "lexical_bm25_score": 0.0, "method_agreement": False}],
    )
    assert dummy_vec_irrelevant.evidence_status == "irrelevant_context"

    # Strong real positive paraphrase distance (0 < dist <= 0.40) is accepted conservatively
    paraphrase = evaluate_retrieval_evidence(
        "How do I keep unmatched records?",
        ["LEFT JOIN preserves every row from the left relation."],
        [{"dense_distance": 0.24, "lexical_bm25_score": 0.0, "method_agreement": False}],
    )
    assert paraphrase.evidence_status == "partial_context"

    conflicting = evaluate_retrieval_evidence(
        "What is the default session token timeout in seconds?",
        [
            "The default session token timeout is 300 seconds.",
            "The default session token timeout is 900 seconds.",
        ],
        [
            {"dense_distance": 0.15, "lexical_bm25_score": 2.1, "method_agreement": True},
            {"dense_distance": 0.16, "lexical_bm25_score": 2.0, "method_agreement": True},
        ],
    )
    assert conflicting.evidence_status == "conflicting_context"
    assert conflicting.conflict_detected is True


def test_chatbot_abstains_on_irrelevant_and_conflicting_without_calling_llm():
    irrelevant_retrieval = {
        "question": "Explain quantum entanglement",
        "course_id": "sql_101",
        "context": ["SQL JOIN combines rows across relational tables."],
        "sources": [{"document_id": "sql_doc", "file_name": "sql.docx", "chunk_index": 0}],
        "signals": [{"dense_distance": 0.91, "lexical_bm25_score": 0.0, "method_agreement": False}],
    }

    with (
        patch(
            "app.services.chatbot_service.rag_pipeline.retrieve_context",
            return_value=irrelevant_retrieval,
        ),
        patch(
            "app.services.chatbot_service.gemini_service.generate_for_task",
            side_effect=AssertionError("LLM should not be called when context is irrelevant"),
        ),
    ):
        res = chatbot_service.ask_question("Explain quantum entanglement", "sql_101")

    assert res["abstained"] is True
    assert res["status"] == "insufficient_context"
    assert res["sources"] == []

    conflicting_retrieval = {
        "question": "What is the session timeout in seconds?",
        "course_id": "sec_101",
        "context": [
            "The session timeout is 300 seconds.",
            "The session timeout is 900 seconds.",
        ],
        "sources": [
            {"document_id": "d1", "file_name": "a.docx", "chunk_index": 0},
            {"document_id": "d2", "file_name": "b.docx", "chunk_index": 0},
        ],
        "signals": None,
    }
    with (
        patch(
            "app.services.chatbot_service.rag_pipeline.retrieve_context",
            return_value=conflicting_retrieval,
        ),
        patch(
            "app.services.chatbot_service.gemini_service.generate_for_task",
            side_effect=AssertionError("LLM should not be called on conflicting context"),
        ),
    ):
        res_conflict = chatbot_service.ask_question("What is the session timeout in seconds?", "sec_101")

    assert res_conflict["abstained"] is True
    assert res_conflict["status"] == "conflicting_context"
    assert res_conflict["sources"] == []


def test_chatbot_abstains_on_invalid_citations_or_unsupported_claims():
    valid_retrieval = {
        "question": "What is SQL SELECT?",
        "course_id": "sql_101",
        "context": ["SQL SELECT retrieves rows from database tables."],
        "sources": [{"document_id": "sql_doc", "file_name": "sql.docx", "chunk_index": 0}],
        "signals": [{"dense_distance": 0.15, "lexical_bm25_score": 2.3, "method_agreement": True}],
    }

    # Fabricated Reference 5
    with (
        patch("app.services.chatbot_service.rag_pipeline.retrieve_context", return_value=valid_retrieval),
        patch(
            "app.services.chatbot_service.gemini_service.generate_for_task",
            return_value="SQL SELECT deletes tables [Reference 5].",
        ),
    ):
        res_bad_cite = chatbot_service.ask_question("What is SQL SELECT?", "sql_101")

    assert res_bad_cite["abstained"] is True
    assert res_bad_cite["status"] == "ungrounded_abstained"
    assert res_bad_cite["sources"] == []

    # Completely off-topic hallucination with zero content term overlap
    with (
        patch("app.services.chatbot_service.rag_pipeline.retrieve_context", return_value=valid_retrieval),
        patch(
            "app.services.chatbot_service.gemini_service.generate_for_task",
            return_value="Bananas contain potassium and grow in tropical climates.",
        ),
    ):
        res_unsupported = chatbot_service.ask_question("What is SQL SELECT?", "sql_101")

    assert res_unsupported["abstained"] is True
    assert res_unsupported["status"] == "ungrounded_abstained"


def test_chatbot_handles_retrieval_failure_and_provider_error():
    with patch(
        "app.services.chatbot_service.rag_pipeline.retrieve_context",
        side_effect=RuntimeError("Vector store offline"),
    ):
        res = chatbot_service.ask_question("What is SQL?", "sql_101")

    assert res["abstained"] is True
    assert res["status"] == "retrieval_error"
    assert res["sources"] == []

    valid_retrieval = {
        "question": "What is SQL?",
        "course_id": "sql_101",
        "context": ["SQL manages relational databases."],
        "sources": [{"document_id": "sql_doc", "file_name": "sql.docx", "chunk_index": 0}],
        "signals": [{"dense_distance": 0.1, "lexical_bm25_score": 2.0, "method_agreement": True}],
    }
    with (
        patch("app.services.chatbot_service.rag_pipeline.retrieve_context", return_value=valid_retrieval),
        patch(
            "app.services.chatbot_service.gemini_service.generate_for_task",
            side_effect=AIProviderError("Upstream timeout"),
        ),
    ):
        with pytest.raises(AIProviderError):
            chatbot_service.ask_question("What is SQL?", "sql_101")

    with (
        patch("app.services.chatbot_service.rag_pipeline.retrieve_context", return_value=valid_retrieval),
        patch("app.services.chatbot_service.gemini_service.generate_for_task", return_value=""),
    ):
        with pytest.raises(AIResponseError):
            chatbot_service.ask_question("What is SQL?", "sql_101")


def test_chatbot_course_scoping_end_to_end_with_isolated_chroma(monkeypatch, tmp_path):
    doc_path = tmp_path / "sql_only.docx"
    doc = Document()
    doc.add_paragraph("SQL INNER JOIN returns matching rows from both relational tables.")
    doc.save(doc_path)

    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embeddings",
        lambda texts: [[0.5, 0.5, 0.5] for _ in texts],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.5, 0.5, 0.5],
    )

    rag_pipeline.ingest_document(str(doc_path), "course_sql_only", "sql_doc", "inst_1")

    # Out-of-course question against SQL course yields irrelevant context and abstains
    res_out = chatbot_service.ask_question(
        "How do React hooks manage component state?",
        "course_sql_only",
    )
    assert res_out["abstained"] is True
    assert res_out["status"] == "insufficient_context"

    # In-course Arabic/mixed question succeeds with grounded answer
    with patch(
        "app.services.chatbot_service.gemini_service.generate_for_task",
        return_value="تعيد INNER JOIN الصفوف المتطابقة بين الجدولين في SQL. [Reference 1]",
    ):
        res_in = chatbot_service.ask_question(
            "كيف تعمل INNER JOIN في SQL؟",
            "course_sql_only",
        )

    assert res_in["status"] == "success"
    assert res_in["abstained"] is False
    assert res_in["sources"][0]["document_id"] == "sql_doc"
    assert check_response_grounding(res_in["answer"], ["SQL INNER JOIN returns matching rows from both relational tables."]).is_grounded
    assert CHATBOT_RETRIEVAL_POLICY.name == "chatbot_conservative"
