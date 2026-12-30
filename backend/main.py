"""The application: `uvicorn main:app`."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from langchain_core.embeddings import Embeddings

from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.routers import search
from app.services.embeddings import build_embedder
from app.services.store import Store


def create_app(
    settings: Settings | None = None,
    embedder: Embeddings | None = None,
    schema: str | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = Store(settings.database_url, embedder or build_embedder(), schema)
        app.state.store = store
        await store.ping()  # loads the samples now if the database is up
        yield
        await store.close()

    app = FastAPI(title="pgvector-hybrid-search-starter", lifespan=lifespan)
    register_exception_handlers(app)
    app.include_router(search.router, prefix="/api/v1")

    @app.get("/health")
    async def health() -> JSONResponse:
        if await app.state.store.ping():
            return JSONResponse({"status": "ok", "database": "ok"})
        return JSONResponse({"status": "error", "database": "unreachable"}, status_code=503)

    return app


app = create_app()
