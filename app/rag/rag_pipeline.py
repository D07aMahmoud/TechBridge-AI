import hashlib
from pathlib import Path
from typing import Any, Literal

from app.core.logging import get_logger
from app.rag.document_loader import load_document
from app.rag.hybrid_retriever import (
    BM25Index,
    RankedCandidate,
    reciprocal_rank_fusion,
)
from app.rag.text_chunker import (
    ChunkStrategy,
    get_chunker_version,
    split_text,
)
from app.services.embedding_service import embedding_service
from app.services.vector_store import vector_store

logger = get_logger(__name__)

RetrievalMode = Literal["hybrid", "dense", "lexical"]


def build_chunk_id(
    *,
    course_id: str,
    document_id: str,
    chunker_version: str,
    chunk_index: int,
    chunk_text: str,
) -> str:
    """Create a deterministic, collision-resistant chunk ID scoped to course and doc."""
    text_digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:12]
    scope_digest = hashlib.sha256(
        f"{course_id}|{document_id}|{chunker_version}".encode("utf-8")
    ).hexdigest()[:8]
    return f"{document_id}_{scope_digest}_{chunk_index:04d}_{text_digest}"


def _dedupe_key(metadata: dict, document: str) -> str:
    """Return a deduplication key that collapses legacy duplicate copies of the same chunk."""
    doc_id = str(metadata.get("document_id") or "")
    chunk_idx = metadata.get("chunk_index")
    content_hash = metadata.get("content_hash")
    if content_hash:
        return f"{doc_id}|{chunk_idx}|{content_hash}"
    text_hash = hashlib.sha256(document.encode("utf-8")).hexdigest()[:16]
    return f"{doc_id}|{chunk_idx}|{text_hash}"


def _dedupe_candidates(
    documents: list[str],
    metadatas: list[dict],
    distances: list[float] | None = None,
) -> tuple[list[str], list[dict], list[str], list[float | None]]:
    """Deduplicate identical chunks while preserving first-seen rank order and aligned distances."""
    deduped_docs: list[str] = []
    deduped_metas: list[dict] = []
    deduped_keys: list[str] = []
    deduped_distances: list[float | None] = []
    seen: set[str] = set()

    for idx, (doc, meta) in enumerate(zip(documents, metadatas)):
        safe_meta = dict(meta or {})
        key = _dedupe_key(safe_meta, doc)
        if key in seen:
            continue
        seen.add(key)
        deduped_docs.append(doc)
        deduped_metas.append(safe_meta)
        deduped_keys.append(key)
        dist_val = (
            float(distances[idx])
            if distances is not None and idx < len(distances) and distances[idx] is not None
            else None
        )
        deduped_distances.append(dist_val)

    return deduped_docs, deduped_metas, deduped_keys, deduped_distances


class RAGPipeline:
    """Handles document ingestion and context retrieval for TechBridge AI RAG."""

    def ingest_document(
        self,
        file_path: str,
        course_id: str,
        document_id: str,
        instructor_id: str,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        chunk_strategy: ChunkStrategy = "structure_aware",
        replace_existing: bool = True,
    ) -> dict:
        if not all(
            isinstance(val, str) and val.strip()
            for val in (course_id, document_id, instructor_id)
        ):
            raise ValueError("Document metadata is required.")

        course_id = course_id.strip()
        document_id = document_id.strip()
        instructor_id = instructor_id.strip()

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        text = load_document(str(path))
        if not text.strip():
            raise ValueError("Document contains no readable text.")

        chunker_version = get_chunker_version(chunk_strategy)
        chunks = split_text(
            text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy=chunk_strategy,
        )
        if not chunks:
            raise ValueError("No text chunks generated.")

        embeddings = embedding_service.generate_embeddings(chunks)
        embedding_model = getattr(embedding_service, "model", "unknown")

        ids = [
            build_chunk_id(
                course_id=course_id,
                document_id=document_id,
                chunker_version=chunker_version,
                chunk_index=index,
                chunk_text=chunk,
            )
            for index, chunk in enumerate(chunks)
        ]

        metadatas = [
            {
                "course_id": course_id,
                "document_id": document_id,
                "instructor_id": instructor_id,
                "file_name": path.name,
                "chunk_index": index,
                "chunk_strategy": chunk_strategy,
                "chunker_version": chunker_version,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "embedding_model": embedding_model,
                "content_hash": hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:16],
            }
            for index, chunk in enumerate(chunks)
        ]

        if replace_existing:
            try:
                vector_store.delete_by_where(
                    {"$and": [{"course_id": course_id}, {"document_id": document_id}]}
                )
            except Exception as exc:
                logger.warning(
                    "Unable to clear prior chunks for course=%s doc=%s (%s); continuing with upsert.",
                    course_id,
                    document_id,
                    type(exc).__name__,
                )

        vector_store.add_documents(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return {
            "status": "success",
            "document_id": document_id,
            "course_id": course_id,
            "chunks_count": len(chunks),
            "chunker_version": chunker_version,
            "embedding_model": embedding_model,
        }

    def _retrieve_dense_candidates_with_distances(
        self,
        question: str,
        course_id: str,
        n_results: int,
    ) -> tuple[list[RankedCandidate], dict[str, float | None]]:
        query_embedding = embedding_service.generate_embedding(question)
        results = vector_store.query_documents(
            query_embedding=query_embedding,
            n_results=n_results,
            where={"course_id": course_id},
        )

        raw_docs = (results.get("documents") or [[]])[0] or []
        raw_metas = (results.get("metadatas") or [[]])[0] or []
        raw_distances = (results.get("distances") or [[]])[0] or []

        deduped_docs, deduped_metas, deduped_keys, deduped_distances = _dedupe_candidates(
            raw_docs, raw_metas, raw_distances
        )

        candidates: list[RankedCandidate] = []
        distances_by_key: dict[str, float | None] = {}
        for idx, (key, doc, meta, dist) in enumerate(
            zip(deduped_keys, deduped_docs, deduped_metas, deduped_distances)
        ):
            score_dist = dist if dist is not None else float(idx)
            distances_by_key[key] = dist
            candidates.append(
                RankedCandidate(
                    key=key,
                    document=doc,
                    metadata=meta,
                    score=1.0 / (1.0 + max(0.0, score_dist)),
                )
            )
        return candidates, distances_by_key

    def _retrieve_dense_candidates(
        self,
        question: str,
        course_id: str,
        n_results: int,
    ) -> list[RankedCandidate]:
        candidates, _ = self._retrieve_dense_candidates_with_distances(
            question, course_id, n_results
        )
        return candidates

    def _retrieve_lexical_candidates(
        self,
        question: str,
        course_id: str,
    ) -> list[RankedCandidate]:
        stored = vector_store.get_documents(where={"course_id": course_id})
        raw_docs = stored.get("documents") or []
        raw_metas = stored.get("metadatas") or []
        if not raw_docs:
            return []

        deduped_docs, deduped_metas, deduped_keys, _ = _dedupe_candidates(
            raw_docs, raw_metas
        )
        index = BM25Index(deduped_docs, deduped_metas, deduped_keys)
        return index.score_query(question)

    def retrieve_context_with_signals(
        self,
        question: str,
        course_id: str,
        n_results: int = 5,
        *,
        retrieval_mode: RetrievalMode = "hybrid",
        rrf_k: int = 60,
    ) -> dict[str, Any]:
        """Retrieve course-scoped chunks along with uncalibrated per-method diagnostics."""
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(course_id, str) or not course_id.strip():
            raise ValueError("Course ID is required.")
        course_id = course_id.strip()

        if n_results <= 0:
            raise ValueError("n_results must be positive.")

        if retrieval_mode not in ("hybrid", "dense", "lexical"):
            raise ValueError(
                f"Unsupported retrieval_mode: {retrieval_mode!r}. "
                "Expected 'hybrid', 'dense', or 'lexical'."
            )

        dense_ranked: list[RankedCandidate] = []
        lexical_ranked: list[RankedCandidate] = []
        distances_by_key: dict[str, float | None] = {}
        mode_used: str = retrieval_mode

        if retrieval_mode == "dense":
            dense_ranked, distances_by_key = self._retrieve_dense_candidates_with_distances(
                question, course_id, n_results=n_results
            )
            selected = dense_ranked[:n_results]
        elif retrieval_mode == "lexical":
            lexical_ranked = self._retrieve_lexical_candidates(question, course_id)
            selected = lexical_ranked[:n_results]
        else:
            candidate_pool = max(n_results * 3, n_results)
            dense_ranked, distances_by_key = self._retrieve_dense_candidates_with_distances(
                question, course_id, n_results=candidate_pool
            )
            try:
                lexical_ranked = self._retrieve_lexical_candidates(
                    question, course_id
                )[:candidate_pool]
            except Exception as exc:
                logger.warning(
                    "Lexical retrieval failed for course=%s (%s); falling back to dense-only.",
                    course_id,
                    type(exc).__name__,
                )
                lexical_ranked = []
                mode_used = "dense_fallback"

            if lexical_ranked and dense_ranked:
                selected = reciprocal_rank_fusion(
                    [dense_ranked, lexical_ranked],
                    k=rrf_k,
                    top_n=n_results,
                )
            elif dense_ranked:
                selected = dense_ranked[:n_results]
                if mode_used == "hybrid":
                    mode_used = "dense_only_no_lexical_match"
            elif lexical_ranked:
                selected = lexical_ranked[:n_results]
                mode_used = "lexical_only"
            else:
                selected = []
                mode_used = "empty"

        dense_ranks = {item.key: idx for idx, item in enumerate(dense_ranked, start=1)}
        lexical_ranks = {item.key: idx for idx, item in enumerate(lexical_ranked, start=1)}
        lexical_scores = {item.key: item.score for item in lexical_ranked}

        signals: list[dict[str, Any]] = []
        for item in selected:
            dist = distances_by_key.get(item.key)
            # Chroma collection uses hnsw:space="cosine" where distance = 1 - cos_sim.
            cos_sim = (
                round(max(-1.0, min(1.0, 1.0 - dist)), 6)
                if dist is not None
                else None
            )
            in_dense = item.key in dense_ranks
            in_lexical = item.key in lexical_ranks
            signals.append({
                "key": item.key,
                "dense_rank": dense_ranks.get(item.key),
                "dense_distance": round(dist, 6) if dist is not None else None,
                "dense_cosine_similarity": cos_sim,
                "lexical_rank": lexical_ranks.get(item.key),
                "lexical_bm25_score": (
                    round(lexical_scores[item.key], 6) if in_lexical else None
                ),
                "rrf_score": round(item.score, 6) if (in_dense and in_lexical) else None,
                "method_agreement": in_dense and in_lexical,
            })

        return {
            "question": question,
            "course_id": course_id,
            "context": [item.document for item in selected],
            "sources": [item.metadata for item in selected],
            "signals": signals,
            "retrieval_mode_used": mode_used,
            "distance_metric": "cosine",
        }

    def retrieve_context(
        self,
        question: str,
        course_id: str,
        n_results: int = 5,
        *,
        retrieval_mode: RetrievalMode = "hybrid",
        rrf_k: int = 60,
    ) -> dict:
        detailed = self.retrieve_context_with_signals(
            question=question,
            course_id=course_id,
            n_results=n_results,
            retrieval_mode=retrieval_mode,
            rrf_k=rrf_k,
        )
        return {
            "question": detailed["question"],
            "course_id": detailed["course_id"],
            "context": detailed["context"],
            "sources": detailed["sources"],
        }


rag_pipeline = RAGPipeline()
