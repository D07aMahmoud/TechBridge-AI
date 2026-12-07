
import pytest

from app.rag.rag_pipeline import rag_pipeline


@pytest.mark.live
def test_rag_document_ingestion_and_retrieval():

    # 1. Ingest document
    ingestion_result = rag_pipeline.ingest_document(
        file_path="tests/test_documents/sample.pdf",
        course_id="test_course_001",
        document_id="test_document_001",
        instructor_id="test_instructor_001"
    )

    print("\nIngestion Result:")
    print(ingestion_result)

    assert ingestion_result["status"] == "success"
    assert ingestion_result["chunks_count"] > 0

    # 2. Retrieve relevant context
    retrieval_result = rag_pipeline.retrieve_context(
        question="What is TechBridge AI Document Testing?",
        course_id="test_course_001",
        n_results=3
    )

    print("\nRetrieved Context:")
    print(retrieval_result["context"])

    assert len(retrieval_result["context"]) > 0

    # 3. Verify source metadata
    assert (
        retrieval_result["sources"][0]["document_id"]
        == "test_document_001"
    )