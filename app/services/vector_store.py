
import chromadb

from app.core.config import CHROMA_DB_PATH


class VectorStore:

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH
        )

        self.collection = self.client.get_or_create_collection(
            name="techbridge_knowledge",
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict] | None = None
    ):
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def search(
        self,
        query_embedding: list[float],
        n_results: int = 5
    ):
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

    def delete_documents(self, ids: list[str]):
        self.collection.delete(ids=ids)


vector_store = VectorStore()