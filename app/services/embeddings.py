"""Turn text into vectors (lists of numbers) using Gemini embeddings."""
from typing import Protocol

from google import genai
from google.genai import types

from app.core.exceptions import ExternalServiceError


class Embedder(Protocol):
    """Anything with these two methods can be used as an embedder (handy for tests)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class GeminiEmbedder:
    BATCH_SIZE = 100  # Gemini accepts up to 100 texts per request

    def __init__(self, api_key: str, model: str, dimension: int) -> None:
        self._client = genai.Client(api_key=api_key) if api_key else None
        self._model = model
        self._dimension = dimension

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if self._client is None:
            raise ExternalServiceError("GEMINI_API_KEY is not set. Add it to your .env file.")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[start : start + self.BATCH_SIZE]
            try:
                result = self._client.models.embed_content(
                    model=self._model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type, output_dimensionality=self._dimension
                    ),
                )
            except Exception as exc:
                raise ExternalServiceError(f"Embedding request failed: {exc}") from exc
            vectors.extend(list(item.values) for item in result.embeddings)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks (task type tells Gemini these are the things to be searched)."""
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question (task type tells Gemini this is the search query)."""
        return self._embed([text], "RETRIEVAL_QUERY")[0]
