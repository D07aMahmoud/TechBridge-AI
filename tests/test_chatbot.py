
from docx import Document

from app.rag.rag_pipeline import rag_pipeline
from app.services.chatbot_service import chatbot_service


def test_chatbot_answer(monkeypatch, tmp_path):

    # 1. Create test document in isolated temporary directory
    test_file = tmp_path / "sql_reference.docx"

    document = Document()

    document.add_paragraph(
        "SQL (Structured Query Language) is used "
        "to manage and query relational databases. "
        "The SELECT statement retrieves data from "
        "database tables."
    )

    document.save(test_file)

    # 2. Mock embeddings so unit test runs offline
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embeddings",
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.1, 0.2, 0.3]
    )

    # 3. Ingest document
    rag_pipeline.ingest_document(
        file_path=str(test_file),
        course_id="chatbot_test_course",
        document_id="sql_test_document",
        instructor_id="test_instructor"
    )

    # 3. Mock Gemini response
    def fake_generate_response(prompt):

        return (
            "SQL is used to manage and query "
            "relational databases. "
            "The SELECT statement retrieves "
            "data from database tables. "
            "[Reference 1]"
        )

    monkeypatch.setattr(
        "app.services.chatbot_service.gemini_service.generate_response",
        fake_generate_response
    )

    # 4. Ask chatbot
    result = chatbot_service.ask_question(
        question="What is SQL used for?",
        course_id="chatbot_test_course"
    )

    # 5. Display results
    print("\nChatbot Answer:")
    print(result["answer"])

    print("\nSources:")
    print(result["sources"])

    # 6. Assertions
    assert result["status"] == "success"

    assert len(result["answer"]) > 0

    assert len(result["sources"]) > 0

    assert any(
        source["document_id"] == "sql_test_document"
        for source in result["sources"]
    )