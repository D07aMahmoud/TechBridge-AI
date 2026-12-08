import chromadb
from docx import Document
import pytest

from app.rag.hybrid_retriever import (
    BM25Index,
    RankedCandidate,
    reciprocal_rank_fusion,
)
from app.rag.migration import backup_chroma_directory, inspect_collection_status
from app.rag.rag_pipeline import rag_pipeline
from app.services.vector_store import vector_store


def _make_docx(path, paragraphs: list[str]) -> str:
    doc = Document()
    for para in paragraphs:
        doc.add_paragraph(para)
    doc.save(path)
    return str(path)


def test_bm25_matches_identifiers_and_arabic_terms():
    docs = [
        "Use INNER JOIN on user_id to combine orders and users.",
        "استعلام SELECT يسترجع البيانات من الجدول باستخدام WHERE.",
        "HTML defines webpage structure with semantic tags.",
    ]
    metas = [{"id": 1}, {"id": 2}, {"id": 3}]
    keys = ["k1", "k2", "k3"]

    index = BM25Index(docs, metas, keys)

    sql_hits = index.score_query("user_id INNER JOIN")
    assert sql_hits and sql_hits[0].key == "k1"

    ar_hits = index.score_query("استرجاع البيانات SELECT")
    assert ar_hits and ar_hits[0].key == "k2"


def test_reciprocal_rank_fusion_is_deterministic():
    c1 = RankedCandidate("a", "doc a", {"document_id": "a"}, 0.9)
    c2 = RankedCandidate("b", "doc b", {"document_id": "b"}, 0.8)
    c3 = RankedCandidate("c", "doc c", {"document_id": "c"}, 0.7)

    fused_1 = reciprocal_rank_fusion([[c1, c2, c3], [c2, c3, c1]], k=60, top_n=3)
    fused_2 = reciprocal_rank_fusion([[c1, c2, c3], [c2, c3, c1]], k=60, top_n=3)

    assert [c.key for c in fused_1] == [c.key for c in fused_2]
    # c2 appears at rank 2 + rank 1 => highest RRF score (1/62 + 1/61)
    assert fused_1[0].key == "b"


def test_reingestion_produces_stable_ids_and_prevents_duplicates(monkeypatch, tmp_path):
    file_path = _make_docx(
        tmp_path / "course_notes.docx",
        [
            "SQL SELECT retrieves rows from relational tables.",
            "WHERE filters rows based on conditions.",
        ],
    )

    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embeddings",
        lambda texts: [[0.2, 0.4, 0.6] for _ in texts],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.2, 0.4, 0.6],
    )

    first = rag_pipeline.ingest_document(
        file_path=file_path,
        course_id="db_101",
        document_id="sql_intro",
        instructor_id="inst_1",
    )
    second = rag_pipeline.ingest_document(
        file_path=file_path,
        course_id="db_101",
        document_id="sql_intro",
        instructor_id="inst_1",
    )

    assert first["chunks_count"] == second["chunks_count"]
    assert vector_store.collection.count() == first["chunks_count"]

    stored = vector_store.get_documents(where={"course_id": "db_101"})
    assert len(stored["documents"]) == first["chunks_count"]
    meta = stored["metadatas"][0]
    assert meta["chunker_version"] == "structure_aware_v1"
    assert meta["embedding_model"] == "gemini-embedding-001"
    assert "content_hash" in meta


def test_course_isolation_blocks_cross_course_leakage(monkeypatch, tmp_path):
    db_file = _make_docx(
        tmp_path / "db.docx",
        ["SQL LEFT JOIN preserves unmatched rows from the left table."],
    )
    py_file = _make_docx(
        tmp_path / "py.docx",
        ["Python list comprehensions transform iterables concisely."],
    )

    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embeddings",
        lambda texts: [[0.5, 0.5, 0.5] for _ in texts],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.5, 0.5, 0.5],
    )

    rag_pipeline.ingest_document(db_file, "course_sql", "doc_sql", "inst_1")
    rag_pipeline.ingest_document(py_file, "course_py", "doc_py", "inst_2")

    sql_result = rag_pipeline.retrieve_context(
        question="Python list comprehensions",
        course_id="course_sql",
        n_results=5,
    )

    assert all(
        src["course_id"] == "course_sql" for src in sql_result["sources"]
    )
    assert all("Python" not in doc for doc in sql_result["context"])


def test_legacy_unversioned_duplicate_chunks_are_handled_and_deduped(monkeypatch):
    # Simulate legacy chroma_db records lacking chunker_version/embedding_model and containing UUID duplicates
    vector_store.add_documents(
        ids=["legacy_1", "legacy_2", "legacy_3"],
        documents=[
            "INNER JOIN returns matching rows.",
            "INNER JOIN returns matching rows.",
            "LEFT JOIN returns all left rows.",
        ],
        embeddings=[
            [0.9, 0.1, 0.0],
            [0.9, 0.1, 0.0],
            [0.7, 0.3, 0.0],
        ],
        metadatas=[
            {"course_id": "legacy_c", "document_id": "d1", "chunk_index": 0},
            {"course_id": "legacy_c", "document_id": "d1", "chunk_index": 0},
            {"course_id": "legacy_c", "document_id": "d2", "chunk_index": 0},
        ],
    )

    status = inspect_collection_status(vector_store.collection)
    assert status["needs_migration"] is True
    assert status["duplicate_chunks"] == 1
    assert status["chunker_versions"]["legacy_unversioned"] == 3

    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.9, 0.1, 0.0],
    )

    result = rag_pipeline.retrieve_context(
        question="Explain LEFT JOIN vs INNER JOIN",
        course_id="legacy_c",
        n_results=5,
    )

    assert len(result["context"]) == 2
    assert len(set(result["context"])) == 2


def test_dense_only_fallback_when_lexical_retrieval_fails(monkeypatch, tmp_path):
    file_path = _make_docx(
        tmp_path / "fallback.docx",
        ["Normalization reduces redundancy in relational databases."],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embeddings",
        lambda texts: [[0.3, 0.6, 0.9] for _ in texts],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.3, 0.6, 0.9],
    )

    rag_pipeline.ingest_document(file_path, "c_fallback", "d_fallback", "inst")

    monkeypatch.setattr(
        vector_store,
        "get_documents",
        lambda where=None: (_ for _ in ()).throw(RuntimeError("Lexical store unavailable")),
    )

    result = rag_pipeline.retrieve_context(
        question="What is normalization?",
        course_id="c_fallback",
        n_results=3,
    )

    assert len(result["context"]) == 1
    assert "Normalization" in result["context"][0]


def test_empty_collection_returns_empty_context_safely(monkeypatch):
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.1, 0.2, 0.3],
    )

    result = rag_pipeline.retrieve_context(
        question="Anything here?",
        course_id="empty_course",
        n_results=5,
    )

    assert result["context"] == []
    assert result["sources"] == []


def test_persistence_across_client_restart_and_backup(monkeypatch, tmp_path):
    persist_dir = tmp_path / "persisted_chroma"
    client_1 = chromadb.PersistentClient(path=str(persist_dir))
    col_1 = client_1.get_or_create_collection(
        name="techbridge_knowledge",
        metadata={"hnsw:space": "cosine"},
    )
    monkeypatch.setattr(vector_store, "client", client_1)
    monkeypatch.setattr(vector_store, "collection", col_1)

    file_path = _make_docx(
        tmp_path / "persist.docx",
        ["Transactions guarantee ACID properties: Atomicity, Consistency, Isolation, Durability."],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embeddings",
        lambda texts: [[0.8, 0.1, 0.1] for _ in texts],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        lambda text: [0.8, 0.1, 0.1],
    )

    rag_pipeline.ingest_document(file_path, "c_persist", "d_acid", "inst_1")

    backup_path = backup_chroma_directory(persist_dir, tmp_path / "backups")
    assert backup_path.exists()

    # Re-open from disk as a fresh client
    client_2 = chromadb.PersistentClient(path=str(persist_dir))
    col_2 = client_2.get_or_create_collection(
        name="techbridge_knowledge",
        metadata={"hnsw:space": "cosine"},
    )
    monkeypatch.setattr(vector_store, "client", client_2)
    monkeypatch.setattr(vector_store, "collection", col_2)

    result = rag_pipeline.retrieve_context(
        question="ACID properties",
        course_id="c_persist",
        n_results=5,
    )
    assert len(result["context"]) == 1
    assert "ACID" in result["context"][0]


def test_invalid_retrieval_mode_raises():
    with pytest.raises(ValueError):
        rag_pipeline.retrieve_context(
            question="SQL?",
            course_id="c1",
            retrieval_mode="invalid",  # type: ignore[arg-type]
        )


def test_vector_store_is_lazy_on_init():
    from app.services.vector_store import VectorStore

    store = VectorStore()
    assert store._client is None
    assert store._collection is None


def test_rag_rejects_whitespace_only_ids(tmp_path):
    doc_path = _make_docx(tmp_path / "ws.docx", ["SQL text"])
    with pytest.raises(ValueError, match="Document metadata"):
        rag_pipeline.ingest_document(doc_path, "   ", "doc1", "inst1")
    with pytest.raises(ValueError, match="Document metadata"):
        rag_pipeline.ingest_document(doc_path, "c1", "   ", "inst1")
    with pytest.raises(ValueError, match="Course ID"):
        rag_pipeline.retrieve_context("What is SQL?", "   ")
