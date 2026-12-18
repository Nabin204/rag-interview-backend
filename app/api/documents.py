"""Document ingestion endpoints."""
from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_ingestion_service
from app.core.exceptions import NotFoundError
from app.db.session import get_db
from app.models.document import Document
from app.schemas.documents import DocumentOut
from app.services.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, ChunkingStrategy
from app.services.ingestion import IngestionService

router = APIRouter(prefix="/api/documents", tags=["Document Ingestion"])


@router.post("/upload", response_model=DocumentOut, status_code=201)
def upload_document(
    file: UploadFile = File(..., description="A .pdf or .txt file"),
    chunking_strategy: ChunkingStrategy = Form(ChunkingStrategy.RECURSIVE),
    chunk_size: int = Form(DEFAULT_CHUNK_SIZE, ge=50, le=4000),
    chunk_overlap: int = Form(DEFAULT_CHUNK_OVERLAP, ge=0, le=1000),
    service: IngestionService = Depends(get_ingestion_service),
) -> Document:
    """Upload a document, split it into chunks, embed them and store everything."""
    data = file.file.read()
    return service.ingest(
        filename=file.filename or "unnamed",
        content_type=file.content_type or "application/octet-stream",
        data=data,
        strategy=chunking_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


@router.get("", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)) -> list[Document]:
    """List metadata of all uploaded documents."""
    return list(db.scalars(select(Document).order_by(Document.created_at.desc())))


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, db: Session = Depends(get_db)) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise NotFoundError("Document not found.")
    return document
