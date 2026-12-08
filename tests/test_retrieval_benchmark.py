"""
Offline reproducible RAG evaluation fixture & regression check.

IMPORTANT METHODOLOGICAL DISCLOSURE:
This benchmark runs completely offline using a deterministic coarse concept-projection
embedding function (NOT live `gemini-embedding-001` neural embeddings). It measures
pipeline behavior—specifically whether structure-aware chunking + hybrid BM25/RRF
recovers exact technical identifiers, code blocks, and bilingual terms without
breaking coarse semantic matching—and must NOT be extrapolated as a live
`gemini-embedding-001` benchmark.
"""

import math
import time

from docx import Document

from app.rag.rag_pipeline import rag_pipeline

CONCEPT_GROUPS: dict[str, tuple[str, ...]] = {
    "sql_joins": ("sql", "join", "joins", "table", "tables", "rows", "relational", "ربط", "الجداول"),
    "python_async": ("python", "async", "await", "coroutine", "event", "loop", "concurrency"),
    "indexing_perf": ("index", "btree", "performance", "query", "latency", "scan", "فهرسة"),
    "security_auth": ("jwt", "token", "auth", "authentication", "password", "hash", "hashing"),
    "transactions": ("acid", "transaction", "rollback", "commit", "isolation", "durability"),
    "errors_debug": ("error", "exception", "null", "traceback", "constraint", "syntax"),
}


def coarse_concept_embedding(text: str) -> list[float]:
    """Deterministic offline concept vector simulating coarse semantic embeddings."""
    lowered = text.lower()
    vec = []
    for terms in CONCEPT_GROUPS.values():
        score = sum(1.0 for term in terms if term in lowered)
        vec.append(score + 0.05)
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


CORPUS_DOCUMENTS: list[tuple[str, list[str]]] = [
    (
        "doc_sql_joins",
        [
            "Relational database tables are combined using SQL JOIN clauses during queries.",
            "```sql\nSELECT u.id, o.amount\nFROM users u\nLEFT JOIN orders o ON u.id = o.user_id;\n```",
            "Note: Error code ERR_AMBIGUOUS_COL occurs when two joined tables share a column name without table aliases.",
        ],
    ),
    (
        "doc_sql_indexing",
        [
            "Database query performance improves when a B-Tree index is created on filter columns.",
            "Use EXPLAIN ANALYZE to inspect sequential scans versus index scans.",
            "الفهرسة (Indexing) تقلل زمن البحث في الجداول الكبيرة وتمنع المسح الكامل.",
        ],
    ),
    (
        "doc_python_async",
        [
            "Python concurrency with asyncio schedules coroutines on an event loop.",
            "```python\nasync def fetch_profile(client, user_id: int):\n    return await client.get_json(f'/users/{user_id}')\n```",
            "Calling blocking time.sleep inside an async coroutine stalls the event loop.",
        ],
    ),
    (
        "doc_security_auth",
        [
            "Authentication tokens must verify signatures before trusting claims.",
            "Always store passwords with salted Argon2id or bcrypt hashes rather than SHA-256.",
            "Error code AUTH_401_EXPIRED indicates the JWT exp claim is in the past.",
        ],
    ),
    (
        "doc_transactions",
        [
            "Database transactions uphold ACID guarantees across multi-step writes.",
            "Use SAVEPOINT and ROLLBACK TO SAVEPOINT when recovering partial SQL work.",
            "Isolation level SERIALIZABLE prevents phantom reads in concurrent SQL transactions.",
        ],
    ),
]

EVAL_QUERIES: list[tuple[str, str, str]] = [
    ("ERR_AMBIGUOUS_COL when joining tables", "doc_sql_joins", "ERR_AMBIGUOUS_COL"),
    ("EXPLAIN ANALYZE sequential scan", "doc_sql_indexing", "EXPLAIN ANALYZE"),
    ("الفهرسة في الجداول الكبيرة", "doc_sql_indexing", "الفهرسة"),
    ("fetch_profile coroutine example", "doc_python_async", "fetch_profile"),
    ("blocking time.sleep in asyncio", "doc_python_async", "time.sleep"),
    ("AUTH_401_EXPIRED JWT error", "doc_security_auth", "AUTH_401_EXPIRED"),
    ("Argon2id password hashing", "doc_security_auth", "Argon2id"),
    ("SAVEPOINT ROLLBACK SQL transaction", "doc_transactions", "SAVEPOINT"),
]


def evaluate_retrieval_configuration(
    monkeypatch,
    tmp_path,
    *,
    chunk_strategy: str,
    retrieval_mode: str,
) -> dict[str, float]:
    """Run controlled offline evaluation on the TechBridge fixture corpus."""
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embeddings",
        lambda texts: [coarse_concept_embedding(t) for t in texts],
    )
    monkeypatch.setattr(
        "app.rag.rag_pipeline.embedding_service.generate_embedding",
        coarse_concept_embedding,
    )

    course_id = f"eval_{chunk_strategy}_{retrieval_mode}"
    for doc_id, paragraphs in CORPUS_DOCUMENTS:
        docx_path = tmp_path / f"{doc_id}_{chunk_strategy}.docx"
        doc = Document()
        for p in paragraphs:
            doc.add_paragraph(p)
        doc.save(docx_path)
        rag_pipeline.ingest_document(
            file_path=str(docx_path),
            course_id=course_id,
            document_id=doc_id,
            instructor_id="eval_instructor",
            chunk_size=180,
            chunk_overlap=30,
            chunk_strategy=chunk_strategy,  # type: ignore[arg-type]
        )

    recall_hits = 0
    mrr_total = 0.0
    latencies_ms: list[float] = []

    for query, expected_doc, expected_evidence in EVAL_QUERIES:
        t0 = time.perf_counter()
        res = rag_pipeline.retrieve_context(
            question=query,
            course_id=course_id,
            n_results=5,
            retrieval_mode=retrieval_mode,  # type: ignore[arg-type]
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        rank_found = None
        for rank, (chunk_text, meta) in enumerate(
            zip(res["context"], res["sources"]), start=1
        ):
            if (
                meta.get("document_id") == expected_doc
                and expected_evidence in chunk_text
            ):
                rank_found = rank
                break

        if rank_found is not None:
            recall_hits += 1
            mrr_total += 1.0 / rank_found

    n_queries = len(EVAL_QUERIES)
    return {
        "recall_at_5": recall_hits / n_queries,
        "mrr_at_5": mrr_total / n_queries,
        "avg_latency_ms": sum(latencies_ms) / n_queries,
    }


def test_offline_retrieval_benchmark_hybrid_beats_coarse_dense_baseline(
    monkeypatch,
    tmp_path,
):
    baseline = evaluate_retrieval_configuration(
        monkeypatch,
        tmp_path,
        chunk_strategy="fixed",
        retrieval_mode="dense",
    )
    hybrid = evaluate_retrieval_configuration(
        monkeypatch,
        tmp_path,
        chunk_strategy="structure_aware",
        retrieval_mode="hybrid",
    )

    assert hybrid["recall_at_5"] >= baseline["recall_at_5"]
    assert hybrid["mrr_at_5"] >= baseline["mrr_at_5"]
    assert hybrid["recall_at_5"] == 1.0
