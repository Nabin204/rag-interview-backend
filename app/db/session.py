"""SQLAlchemy engine, session factory and base class for the SQL database."""
from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings

_settings = get_settings()

# SQLite needs this flag because FastAPI may use a connection from different threads.
_connect_args = {"check_same_thread": False} if _settings.database_url.startswith("sqlite") else {}

engine = create_engine(_settings.database_url, connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    """All database models inherit from this class."""


def get_db() -> Iterator[Session]:
    """FastAPI dependency: open a DB session for one request, then close it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all tables if they do not exist yet."""
    import app.models  # noqa: F401  (importing registers the models on Base)

    Base.metadata.create_all(bind=engine)
