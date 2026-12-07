import shutil
import tempfile

import chromadb
import pytest

_TEST_CHROMA_DIR: str | None = None


def pytest_configure(config):
    """Register markers and redirect import-time ChromaDB away from workspace."""
    global _TEST_CHROMA_DIR

    config.addinivalue_line(
        "markers",
        "live: tests that call external live AI APIs"
    )

    import app.core.config as app_config

    _TEST_CHROMA_DIR = tempfile.mkdtemp(
        prefix="techbridge_test_chroma_"
    )
    app_config.CHROMA_DB_PATH = _TEST_CHROMA_DIR


def pytest_unconfigure(config):
    """Clean up the temporary import-time ChromaDB directory."""
    if _TEST_CHROMA_DIR:
        shutil.rmtree(_TEST_CHROMA_DIR, ignore_errors=True)


@pytest.fixture(autouse=True)
def isolated_chroma_db(tmp_path, monkeypatch):
    """Isolate every test to a clean per-test ChromaDB directory."""
    from app.services.vector_store import vector_store

    chroma_dir = tmp_path / "chroma_db"
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name="techbridge_knowledge",
        metadata={"hnsw:space": "cosine"}
    )

    monkeypatch.setattr(vector_store, "client", client)
    monkeypatch.setattr(vector_store, "collection", collection)
    yield collection
