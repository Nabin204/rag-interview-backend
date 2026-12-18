from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, examples=["What is this document about?"])
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        pattern=r"^[A-Za-z0-9_\-]+$",
        description="Reuse the session_id from a previous reply to continue that conversation. "
        "Leave empty to start a new one.",
    )
    document_id: str | None = Field(
        default=None, description="Optional: only search inside this one document."
    )


class SourceChunk(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float
    text_preview: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    intent: Literal["question", "booking"]
    sources: list[SourceChunk] = []
    booking_id: int | None = Field(default=None, description="Set only when a booking was saved.")


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]
