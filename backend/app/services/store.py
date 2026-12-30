"""What the routes use. It prepares the table on first use, so the API also starts
when the database is not up yet."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.embeddings import Embeddings
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.core.exceptions import AppError
from app.services.database import (
    create_table,
    embed_texts,
    insert_texts,
    is_empty,
    make_engine,
)
from app.services.search import Hit, search
from app.services.texts import SAMPLES, read_texts

logger = logging.getLogger("uvicorn.error")

# A refused connection can reach us as OSError or TimeoutError, not wrapped by SQLAlchemy.
DATABASE_ERRORS = (SQLAlchemyError, OSError, TimeoutError)


class Store:
    def __init__(self, url: str, embedder: Embeddings, schema: str | None = None) -> None:
        self.engine = make_engine(url, schema)
        self.embedder = embedder
        self.schema = schema
        self._ready = False
        self._lock = asyncio.Lock()

    async def prepare(self) -> None:
        """Creates the table, and loads the samples only when it is empty."""
        async with self._lock:
            if self._ready:
                return
            async with self.engine.begin() as conn:
                await create_table(conn, self.schema)
                if await is_empty(conn):
                    samples = read_texts(SAMPLES / "texts.json")
                    await insert_texts(conn, samples, await embed_texts(samples, self.embedder))
            self._ready = True

    async def search(self, query: str) -> list[Hit]:
        async with self._database():
            await self.prepare()
            return await search(self.engine, self.embedder, query)

    async def ping(self) -> bool:
        try:
            async with self._database():
                await self.prepare()
                async with self.engine.connect() as conn:
                    await conn.execute(text("SELECT 1 FROM chunks LIMIT 1"))
            return True
        except AppError:
            return False

    async def close(self) -> None:
        await self.engine.dispose()

    @asynccontextmanager
    async def _database(self) -> AsyncIterator[None]:
        try:
            yield
        except DATABASE_ERRORS as exc:
            # Prepare again next time: the database may come back empty.
            self._ready = False
            # The class name only: the message can hold the query or the password.
            logger.error("Database error: %s", type(exc).__name__)
            raise AppError("DATABASE_UNAVAILABLE", "The database is not available.", 503) from exc
