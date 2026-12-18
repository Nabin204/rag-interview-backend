"""Dependency providers. FastAPI calls these to build the objects each route needs.

Expensive objects (clients) are created once with lru_cache. Tests replace these
functions with fakes using app.dependency_overrides.
"""
from functools import lru_cache

import redis
from fastapi import Depends
from qdrant_client import QdrantClient
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.services.chat import ChatService
from app.services.embeddings import Embedder, GeminiEmbedder
from app.services.ingestion import IngestionService
from app.services.llm import LLM, GeminiLLM
from app.services.memory import ChatMemory
from app.services.rag import RagService
from app.services.vector_store import VectorStore


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    return GeminiEmbedder(s.gemini_api_key, s.gemini_embedding_model, s.embedding_dimension)


@lru_cache
def get_llm() -> LLM:
    s = get_settings()
    return GeminiLLM(s.gemini_api_key, s.gemini_chat_model)


@lru_cache
def get_vector_store() -> VectorStore:
    s = get_settings()
    client = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None)
    return VectorStore(client, s.qdrant_collection, s.embedding_dimension)


@lru_cache
def get_memory() -> ChatMemory:
    s = get_settings()
    client = redis.Redis.from_url(s.redis_url, decode_responses=True)
    return ChatMemory(client, s.history_max_messages, s.session_ttl_seconds)


def get_ingestion_service(
    db: Session = Depends(get_db),
    embedder: Embedder = Depends(get_embedder),
    vector_store: VectorStore = Depends(get_vector_store),
    settings: Settings = Depends(get_settings),
) -> IngestionService:
    return IngestionService(db, embedder, vector_store, settings.max_upload_mb * 1024 * 1024)


def get_chat_service(
    db: Session = Depends(get_db),
    embedder: Embedder = Depends(get_embedder),
    llm: LLM = Depends(get_llm),
    vector_store: VectorStore = Depends(get_vector_store),
    memory: ChatMemory = Depends(get_memory),
    settings: Settings = Depends(get_settings),
) -> ChatService:
    rag = RagService(embedder, llm, vector_store, settings.retrieval_top_k)
    return ChatService(rag, memory, llm, db)
