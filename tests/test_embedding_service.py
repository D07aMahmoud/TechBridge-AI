import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.core.exceptions import (
    AIProviderError,
    AIResponseError,
    ConfigurationError,
)
from app.core.logging import REDACTED
from app.services import embedding_service as embedding_module
from app.services.embedding_service import EmbeddingService


@pytest.fixture(autouse=True)
def block_live_genai_client(monkeypatch):
    """Ensure zero live google.genai.Client calls can occur in offline tests."""

    def _forbid_live_client(*args, **kwargs):
        raise AssertionError("Live genai.Client must not be called in offline tests.")

    monkeypatch.setattr(embedding_module.genai, "Client", _forbid_live_client)


def test_embedding_service_instantiation_without_api_key_is_lazy(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client_factory = MagicMock()
    monkeypatch.setattr(embedding_module.genai, "Client", client_factory)

    service = EmbeddingService()

    assert service.model == "gemini-embedding-001"
    assert service._client is None
    client_factory.assert_not_called()


@pytest.mark.parametrize(
    "bad_key",
    [None, "", "   ", "your-gemini-api-key-here", "changeme"],
)
def test_embedding_service_missing_or_invalid_key_raises_at_call_time(monkeypatch, bad_key):
    if bad_key is None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_KEY", bad_key)

    service = EmbeddingService()

    with pytest.raises(ConfigurationError):
        service.generate_embedding("SQL SELECT statement")

    with pytest.raises(ConfigurationError):
        service.generate_embeddings(["SQL SELECT statement"])


def test_embedding_service_lazy_init_and_output_contracts(monkeypatch):
    synthetic_key = "AIzaSySyntheticEmbedKey12345678901"
    monkeypatch.setenv("GEMINI_API_KEY", synthetic_key)

    mock_client = MagicMock()
    mock_client.models.embed_content.side_effect = [
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.4, 0.5, 0.6])]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.7, 0.8, 0.9])]),
    ]
    client_factory = MagicMock(return_value=mock_client)
    monkeypatch.setattr(embedding_module.genai, "Client", client_factory)

    service = EmbeddingService()
    client_factory.assert_not_called()

    single = service.generate_embedding("Chunk one")
    batch = service.generate_embeddings(["Chunk two", "Chunk three"])

    assert single == [0.1, 0.2, 0.3]
    assert batch == [[0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    client_factory.assert_called_once_with(api_key=synthetic_key)
    assert mock_client.models.embed_content.call_count == 3
    mock_client.models.embed_content.assert_any_call(
        model="gemini-embedding-001",
        contents="Chunk one",
    )


@pytest.mark.parametrize("bad_text", ["", "   ", "\n\t"])
def test_embedding_service_empty_text_raises_value_error_without_client(monkeypatch, bad_text):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client_factory = MagicMock()
    monkeypatch.setattr(embedding_module.genai, "Client", client_factory)

    service = EmbeddingService()

    with pytest.raises(ValueError, match="Text cannot be empty"):
        service.generate_embedding(bad_text)

    client_factory.assert_not_called()


def test_embedding_service_sdk_failure_wrapped_and_redacted(monkeypatch, caplog):
    synthetic_key = "AIzaSySyntheticEmbedSecret123456789"
    monkeypatch.setenv("GEMINI_API_KEY", synthetic_key)

    mock_client = MagicMock()
    mock_client.models.embed_content.side_effect = RuntimeError(
        f"Embed failed for https://generativelanguage.googleapis.com/v1?key={synthetic_key} "
        f"with GEMINI_API_KEY={synthetic_key}"
    )
    monkeypatch.setattr(
        embedding_module.genai,
        "Client",
        MagicMock(return_value=mock_client),
    )

    service = EmbeddingService()

    with caplog.at_level(logging.ERROR, logger=embedding_module.logger.name):
        with pytest.raises(AIProviderError) as exc_info:
            service.generate_embedding("SQL JOIN")

    assert synthetic_key not in str(exc_info.value)
    assert "generativelanguage.googleapis.com" not in str(exc_info.value)
    assert synthetic_key not in caplog.text
    assert REDACTED in caplog.text


def test_embedding_service_client_init_failure_wrapped(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticEmbedInitFail123456")
    monkeypatch.setattr(
        embedding_module.genai,
        "Client",
        MagicMock(side_effect=OSError("Connection error")),
    )

    service = EmbeddingService()

    with pytest.raises(AIProviderError, match="OSError"):
        service.generate_embedding("SQL JOIN")


@pytest.mark.parametrize(
    "bad_response",
    [
        None,
        SimpleNamespace(embeddings=[]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=None)]),
        SimpleNamespace(embeddings=[SimpleNamespace(values=[])]),
    ],
)
def test_embedding_service_empty_response_raises_ai_response_error(monkeypatch, bad_response):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticEmptyEmbedResp12345")

    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = bad_response
    monkeypatch.setattr(
        embedding_module.genai,
        "Client",
        MagicMock(return_value=mock_client),
    )

    service = EmbeddingService()

    with pytest.raises(AIResponseError):
        service.generate_embedding("SQL JOIN")


def test_embedding_service_deduplicates_and_batches_large_inputs(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySyntheticBatchEmbedKey123456")

    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[
            SimpleNamespace(values=[1.0, 0.0]),
            SimpleNamespace(values=[0.0, 1.0]),
            SimpleNamespace(values=[0.5, 0.5]),
        ]
    )
    monkeypatch.setattr(
        embedding_module.genai,
        "Client",
        MagicMock(return_value=mock_client),
    )

    service = EmbeddingService(batch_size=16)
    vectors = service.generate_embeddings(["Chunk A", "Chunk A", "Chunk B", "Chunk C"])

    assert len(vectors) == 4
    assert vectors[0] == vectors[1] == [1.0, 0.0]
    assert vectors[2] == [0.0, 1.0]
    assert vectors[3] == [0.5, 0.5]
    mock_client.models.embed_content.assert_called_once_with(
        model="gemini-embedding-001",
        contents=["Chunk A", "Chunk B", "Chunk C"],
    )
