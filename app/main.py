"""FastAPI application entry point. Run with:  uvicorn app.main:app --reload"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import chat, documents
from app.core.exceptions import AppError
from app.db.session import init_db

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()  # create SQL tables on startup
    yield


async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


def create_app() -> FastAPI:
    application = FastAPI(
        title="Document RAG + Interview Booking API",
        description="Upload documents, chat with them using manual RAG, and book interviews.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.add_exception_handler(AppError, app_error_handler)
    application.include_router(documents.router)
    application.include_router(chat.router)

    @application.get("/health", tags=["Health"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()
