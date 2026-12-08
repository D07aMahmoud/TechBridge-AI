import chromadb

from app.core import config as app_config


class VectorStore:
    """Lazy wrapper around ChromaDB PersistentClient and techbridge_knowledge collection."""

    def __init__(self) -> None:
        self._client = None
        self._collection = None

    @property
    def client(self):
        if self._client is None:
            self._client = chromadb.PersistentClient(
                path=app_config._resolve_chroma_db_path()
            )
        return self._client

    @client.setter
    def client(self, value) -> None:
        self._client = value

    @client.deleter
    def client(self) -> None:
        self._client = None

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name="techbridge_knowledge",
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    @collection.setter
    def collection(self, value) -> None:
        self._collection = value

    @collection.deleter
    def collection(self) -> None:
        self._collection = None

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

    def query_documents(
        self,
        query_embedding: list[float],
        n_results: int = 5,
        where: dict | None = None,
    ) -> dict:
        """Query collection with optional metadata filter and empty-collection safety."""
        if n_results <= 0:
            raise ValueError("n_results must be positive.")

        total_count = self.collection.count()
        if total_count == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        effective_n = min(n_results, total_count)
        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": effective_n,
        }
        if where is not None:
            kwargs["where"] = where

        return self.collection.query(**kwargs)

    def get_documents(
        self,
        where: dict | None = None,
    ) -> dict:
        """Fetch stored chunks and metadata matching an optional filter."""
        kwargs: dict = {"include": ["documents", "metadatas"]}
        if where is not None:
            kwargs["where"] = where
        return self.collection.get(**kwargs)

    def delete_documents(self, ids: list[str]):
        if not ids:
            return
        self.collection.delete(ids=ids)

    def delete_by_where(self, where: dict):
        """Delete all documents matching a metadata filter."""
        self.collection.delete(where=where)


vector_store = VectorStore()
