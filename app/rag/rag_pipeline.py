
from pathlib import Path
from uuid import uuid4

from app.rag.document_loader import load_document
from app.rag.text_chunker import split_text

from app.services.embedding_service import embedding_service
from app.services.vector_store import vector_store


class RAGPipeline:
    """
    Handles document ingestion and context retrieval
    for the TechBridge AI RAG system.
    """

    def ingest_document(
        self,
        file_path: str,
        course_id: str,
        document_id: str,
        instructor_id: str
    ) -> dict:

        # Validate metadata
        if not all([course_id, document_id, instructor_id]):
            raise ValueError("Document metadata is required.")

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {file_path}"
            )

        # 1. Extract text from PDF or DOCX
        text = load_document(str(path))

        if not text.strip():
            raise ValueError(
                "Document contains no readable text."
            )

        # 2. Split text into chunks
        chunks = split_text(text)

        if not chunks:
            raise ValueError(
                "No text chunks generated."
            )

        # 3. Generate embeddings
        embeddings = embedding_service.generate_embeddings(
            chunks
        )

        # 4. Generate unique IDs
        ids = [
            f"{document_id}_{uuid4().hex}"
            for _ in chunks
        ]

        # 5. Prepare metadata
        metadatas = [
            {
                "course_id": course_id,
                "document_id": document_id,
                "instructor_id": instructor_id,
                "file_name": path.name,
                "chunk_index": index
            }
            for index in range(len(chunks))
        ]

        # 6. Store chunks in ChromaDB
        vector_store.add_documents(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return {
            "status": "success",
            "document_id": document_id,
            "course_id": course_id,
            "chunks_count": len(chunks)
        }

    def retrieve_context(
        self,
        question: str,
        course_id: str,
        n_results: int = 5
    ) -> dict:

        # Validate input
        if not question or not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        if not course_id:
            raise ValueError(
                "Course ID is required."
            )

        if n_results <= 0:
            raise ValueError(
                "n_results must be positive."
            )

        # 1. Generate question embedding
        query_embedding = (
            embedding_service.generate_embedding(question)
        )

        # 2. Retrieve relevant chunks from the same course
        results = vector_store.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where={"course_id": course_id}
        )

        # 3. Extract retrieved documents and metadata
        documents = results["documents"][0] or []
        metadatas = results["metadatas"][0] or []

        return {
            "question": question,
            "course_id": course_id,
            "context": documents,
            "sources": metadatas
        }


# Create a reusable pipeline instance
rag_pipeline = RAGPipeline()