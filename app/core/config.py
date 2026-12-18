"""Application settings, loaded from environment variables / the .env file."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Gemini (LLM + embeddings)
    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 768

    # Qdrant (vector database)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "documents"

    # Redis (chat memory)
    redis_url: str = "redis://localhost:6379/0"

    # SQL database (document metadata + interview bookings)
    database_url: str = "sqlite:///./app.db"

    # Behaviour
    retrieval_top_k: int = 4
    history_max_messages: int = 10
    session_ttl_seconds: int = 86400  # 24 hours
    max_upload_mb: int = 10


@lru_cache
def get_settings() -> Settings:
    """Create the settings object once and reuse it."""
    return Settings()
