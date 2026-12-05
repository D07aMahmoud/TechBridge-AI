
from google import genai

from app.core.config import GEMINI_API_KEY


class EmbeddingService:

    def __init__(self):
        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        self.model = "gemini-embedding-001"

    def generate_embedding(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        response = self.client.models.embed_content(
            model=self.model,
            contents=text
        )

        return response.embeddings[0].values

    def generate_embeddings(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        return [
            self.generate_embedding(text)
            for text in texts
        ]


embedding_service = EmbeddingService()