from typing import Any

from google import genai

from app.core.config import get_gemini_api_key
from app.core.exceptions import (
    AIProviderError,
    AIResponseError,
    ConfigurationError,
)
from app.core.logging import get_logger, redact_secrets

logger = get_logger(__name__)

_DEFAULT_BATCH_SIZE = 16


class EmbeddingService:
    """Generates text embeddings lazily via the Google GenAI SDK."""

    def __init__(self, batch_size: int = _DEFAULT_BATCH_SIZE) -> None:
        self._client: Any | None = None
        self.model = "gemini-embedding-001"
        self.batch_size = max(1, batch_size)

    def _get_client(self) -> Any:
        """Lazily initialize and return the Gemini SDK client."""
        if self._client is not None:
            return self._client

        api_key = get_gemini_api_key()
        try:
            self._client = genai.Client(api_key=api_key)
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.error(
                "Failed to initialize Gemini embedding client (%s): %s",
                type(exc).__name__,
                redact_secrets(str(exc)),
            )
            raise AIProviderError(
                f"Failed to initialize Gemini embedding client ({type(exc).__name__})."
            ) from None

        return self._client

    def _embed_payload(self, contents: str | list[str]) -> list[list[float]]:
        client = self._get_client()
        try:
            response = client.models.embed_content(
                model=self.model,
                contents=contents,
            )
        except (ConfigurationError, AIProviderError, AIResponseError):
            raise
        except Exception as exc:
            logger.error(
                "Gemini embedding request failed (%s): %s",
                type(exc).__name__,
                redact_secrets(str(exc)),
            )
            raise AIProviderError(
                f"Gemini embedding request failed ({type(exc).__name__})."
            ) from None

        embeddings = getattr(response, "embeddings", None) if response is not None else None
        if not embeddings:
            raise AIResponseError("Gemini returned an empty embedding response.")

        vectors: list[list[float]] = []
        for item in embeddings:
            values = getattr(item, "values", None)
            if not values:
                raise AIResponseError("Gemini returned an invalid embedding payload.")
            vectors.append(values)
        return vectors

    def generate_embedding(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")
        return self._embed_payload(text)[0]

    def generate_embeddings(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        if not texts:
            return []

        for text in texts:
            if not text or not text.strip():
                raise ValueError("Text cannot be empty.")

        # Deduplicate identical chunks while preserving original order
        unique_texts = list(dict.fromkeys(texts))
        cache: dict[str, list[float]] = {}

        if len(unique_texts) <= 2 or self.batch_size <= 1:
            for item in unique_texts:
                cache[item] = self.generate_embedding(item)
        else:
            for start in range(0, len(unique_texts), self.batch_size):
                batch = unique_texts[start:start + self.batch_size]
                batch_vectors = self._embed_payload(batch)
                if len(batch_vectors) == len(batch):
                    for item, vec in zip(batch, batch_vectors):
                        cache[item] = vec
                else:
                    for item in batch:
                        cache[item] = self.generate_embedding(item)

        return [cache[text] for text in texts]


embedding_service = EmbeddingService()
