"""Conversational RAG + interview booking endpoints."""
import uuid

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_chat_service, get_memory
from app.db.session import get_db
from app.models.booking import Booking
from app.schemas.chat import ChatRequest, ChatResponse, HistoryResponse, SourceChunk
from app.schemas.documents import BookingOut
from app.services.chat import ChatService
from app.services.memory import ChatMemory

router = APIRouter(prefix="/api", tags=["Conversational RAG"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, service: ChatService = Depends(get_chat_service)) -> ChatResponse:
    """Ask a question about your documents, or ask to book an interview."""
    session_id = request.session_id or uuid.uuid4().hex
    result = service.handle(session_id, request.message, request.document_id)
    return ChatResponse(
        session_id=session_id,
        answer=result.answer,
        intent=result.intent,
        sources=[
            SourceChunk(
                document_id=c.document_id,
                filename=c.filename,
                chunk_index=c.chunk_index,
                score=round(c.score, 4),
                text_preview=c.text[:200],
            )
            for c in result.sources
        ],
        booking_id=result.booking_id,
    )


@router.get("/chat/{session_id}/history", response_model=HistoryResponse)
def get_history(session_id: str, memory: ChatMemory = Depends(get_memory)) -> HistoryResponse:
    """Show the conversation stored in Redis for a session."""
    return HistoryResponse(session_id=session_id, messages=memory.get_history(session_id))


@router.delete("/chat/{session_id}", status_code=204)
def clear_session(session_id: str, memory: ChatMemory = Depends(get_memory)) -> None:
    """Forget a conversation (history and any unfinished booking)."""
    memory.clear_session(session_id)


@router.get("/bookings", response_model=list[BookingOut], tags=["Interview Booking"])
def list_bookings(db: Session = Depends(get_db)) -> list[Booking]:
    """List every interview booking saved in the database."""
    return list(db.scalars(select(Booking).order_by(Booking.id)))
