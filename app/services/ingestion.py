"""The whole upload pipeline: extract -> chunk -> embed -> store vectors -> store metadata."""
import uuid

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.exceptions import AppError, InvalidInputError, UnsupportedFileError
from app.models.document import Document
from app.services.chunking import ChunkingStrategy, chunk_text
from app.services.embeddings import Embedder
from app.services.text_extraction import SUPPORTED_EXTENSIONS, extract_text, get_extension
from app.services.vector_store import VectorStore


class IngestionService:
    def __init__(
        self, db: Session, embedder: Embedder, vector_store: VectorStore, max_upload_bytes: int
    ) -> None:
        self._db = db
        self._embedder = embedder
        self._vector_store = vector_store
        self._max_upload_bytes = max_upload_bytes

    def ingest(
        self,
        filename: str,
        content_type: str,
        data: bytes,
        strategy: ChunkingStrategy,
        chunk_size: int,
        chunk_overlap: int,
    ) -> Document:
        # Cheap checks first, before spending any embedding quota.
        if get_extension(filename) not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileError("Only .pdf and .txt files are supported.")
        if len(data) > self._max_upload_bytes:
            raise InvalidInputError(
                f"File is too large. Maximum size is {self._max_upload_bytes // (1024 * 1024)} MB."
            )

        text = extract_text(filename, data)
        try:
            chunks = chunk_text(text, strategy, chunk_size, chunk_overlap)
        except ValueError as exc:
            raise InvalidInputError(str(exc)) from exc

        vectors = self._embedder.embed_documents(chunks)

        document_id = str(uuid.uuid4())
        self._vector_store.add_chunks(document_id, filename, chunks, vectors)

        document = Document(
            id=document_id,
            filename=filename,
            content_type=content_type,
            chunking_strategy=strategy.value,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_count=len(chunks),
            character_count=len(text),
        )
        try:
            self._db.add(document)
            self._db.commit()
        except SQLAlchemyError as exc:
            self._db.rollback()
            self._vector_store.delete_document(document_id)  # keep both stores consistent
            raise AppError("Could not save document metadata.") from exc
        return document
