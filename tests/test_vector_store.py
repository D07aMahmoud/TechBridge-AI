
import pytest

from app.services.embedding_service import embedding_service
from app.services.vector_store import vector_store


@pytest.mark.live
def test_vector_store_retrieval():

    documents = [
        "Python is a programming language used for software development.",
        "SQL is used to manage and query relational databases.",
        "HTML is used to structure web pages."
    ]

    ids = ["test_1", "test_2", "test_3"]

    embeddings = embedding_service.generate_embeddings(
        documents
    )

    vector_store.add_documents(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=[
            {"course": "Programming"},
            {"course": "Database"},
            {"course": "Web Development"}
        ]
    )

    question = "What language is used to query relational databases?"

    query_embedding = embedding_service.generate_embedding(
        question
    )

    results = vector_store.search(
        query_embedding=query_embedding,
        n_results=1
    )

    retrieved_document = results["documents"][0][0]

    print("\nRetrieved Document:")
    print(retrieved_document)

    assert "SQL" in retrieved_document

    vector_store.delete_documents(ids)