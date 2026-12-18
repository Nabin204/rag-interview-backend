from datetime import date, datetime, time

from pydantic import BaseModel, ConfigDict

from app.services.chunking import ChunkingStrategy


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    content_type: str
    chunking_strategy: ChunkingStrategy
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    character_count: int
    created_at: datetime


class BookingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    name: str
    email: str
    interview_date: date
    interview_time: time
    created_at: datetime
