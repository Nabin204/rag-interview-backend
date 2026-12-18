"""Qdrant vector database wrapper: store chunk vectors and search them by similarity."""
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.exceptions import ExternalServiceError


@dataclass
class RetrievedChunk:
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float  # cosine similarity, higher = more relevant


def _document_filter(document_id: str) -> Filter:
    return Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))])


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, dimension: int) -> None:
        self._client = client
        self._collection = collection
        self._dimension = dimension
        self._ready = False

    def _ensure_collection(self) -> None:
        """Create the collection the first time we need it."""
        if self._ready:
            return
        try:
            if not self._client.collection_exists(self._collection):
                self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config=VectorParams(size=self._dimension, distance=Distance.COSINE),
                )
            self._ready = True
        except Exception as exc:
            raise ExternalServiceError(f"Cannot reach Qdrant: {exc}") from exc

    def add_chunks(
        self, document_id: str, filename: str, chunks: list[str], vectors: list[list[float]]
    ) -> None:
        self._ensure_collection()
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": index,
                    "text": chunk,
                },
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors))
        ]
        try:
            self._client.upsert(collection_name=self._collection, points=points)
        except Exception as exc:
            raise ExternalServiceError(f"Failed to store vectors in Qdrant: {exc}") from exc

    def search(
        self, vector: list[float], top_k: int, document_id: str | None = None
    ) -> list[RetrievedChunk]:
        """Return the `top_k` chunks most similar to `vector` (optionally for one document)."""
        self._ensure_collection()
        try:
            response = self._client.query_points(
                collection_name=self._collection,
                query=vector,
                limit=top_k,
                query_filter=_document_filter(document_id) if document_id else None,
                with_payload=True,
            )
        except Exception as exc:
            raise ExternalServiceError(f"Qdrant search failed: {exc}") from exc
        return [
            RetrievedChunk(
                document_id=point.payload["document_id"],
                filename=point.payload["filename"],
                chunk_index=point.payload["chunk_index"],
                text=point.payload["text"],
                score=point.score,
            )
            for point in response.points
        ]

    def delete_document(self, document_id: str) -> None:
        """Remove every chunk of a document (used to roll back a failed upload)."""
        try:
            self._client.delete(
                collection_name=self._collection,
                points_selector=FilterSelector(filter=_document_filter(document_id)),
            )
        except Exception:
            pass  # best effort cleanup; the original error is more important
