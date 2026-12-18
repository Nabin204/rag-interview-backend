"""Shared test setup: fake Gemini, fake Redis, in-memory Qdrant and in-memory SQLite.

No internet, Docker or API key is needed to run the tests.
"""
import re
import zlib
from dataclasses import dataclass

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.models  # noqa: F401  (registers the tables)
from app.api.deps import get_embedder, get_llm, get_memory, get_vector_store
from app.db.session import Base, get_db
from app.main import create_app
from app.services.memory import ChatMemory
from app.services.vector_store import VectorStore

DIMENSION = 64


class FakeEmbedder:
    """Bag-of-words embedder: texts sharing words get similar vectors. Deterministic."""

    def _vector(self, text: str) -> list[float]:
        vector = np.zeros(DIMENSION)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[zlib.crc32(word.encode()) % DIMENSION] += 1.0
        return vector.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeLLM:
    """Records every call. Booking analysis results are scripted per test via json_queue."""

    def __init__(self) -> None:
        self.json_queue: list[dict] = []
        self.text_calls: list[list[dict]] = []

    def generate_json(self, system_instruction: str, prompt: str) -> dict:
        return self.json_queue.pop(0) if self.json_queue else {"intent": "question"}

    def generate_text(self, system_instruction: str, messages: list[dict]) -> str:
        self.text_calls.append(messages)
        return "FAKE ANSWER"


class FakeRedis:
    """The tiny part of the Redis API that ChatMemory uses."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value, ex=None):
        self.data[key] = value

    def delete(self, key):
        self.data.pop(key, None)


@dataclass
class Context:
    client: TestClient
    llm: FakeLLM
    redis: FakeRedis
    memory: ChatMemory
    vector_store: VectorStore
    session_factory: sessionmaker


@pytest.fixture
def ctx() -> Context:
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    def override_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    embedder, llm, fake_redis = FakeEmbedder(), FakeLLM(), FakeRedis()
    memory = ChatMemory(fake_redis, max_messages=10, ttl_seconds=60)
    vector_store = VectorStore(QdrantClient(":memory:"), "test_docs", DIMENSION)

    application = create_app()
    application.dependency_overrides[get_db] = override_db
    application.dependency_overrides[get_embedder] = lambda: embedder
    application.dependency_overrides[get_llm] = lambda: llm
    application.dependency_overrides[get_memory] = lambda: memory
    application.dependency_overrides[get_vector_store] = lambda: vector_store

    # Not using "with TestClient(...)": that would run startup code against the real database.
    return Context(TestClient(application), llm, fake_redis, memory, vector_store, session_factory)
