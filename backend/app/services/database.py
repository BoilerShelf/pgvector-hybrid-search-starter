"""The engine, the table and loading texts into it."""

import asyncio
from pathlib import Path

from langchain_core.embeddings import Embeddings
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from app.services.texts import Text

SCHEMA_SQL = (Path(__file__).resolve().parents[1] / "schema.sql").read_text(encoding="utf-8")
LOCK = 7_301_011  # any fixed number: two processes must not create or load at the same time


def make_engine(url: str, schema: str | None = None, **options: object) -> AsyncEngine:
    """`schema` keeps the tests and the measurement away from the texts you loaded."""
    connect_args: dict[str, object] = {"timeout": 5, "command_timeout": 60}
    if schema:
        connect_args["server_settings"] = {"search_path": f"{schema},public"}
    return create_async_engine(url, connect_args=connect_args, pool_pre_ping=True, **options)


def to_vector(values: list[float]) -> str:
    return "[" + ",".join(map(str, values)) + "]"


async def create_table(conn: AsyncConnection, schema: str | None = None) -> None:
    await conn.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": LOCK})
    await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public"))
    if schema:
        await conn.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema}"))
    for statement in SCHEMA_SQL.split(";"):
        if statement.strip():
            await conn.execute(text(statement))


async def is_empty(conn: AsyncConnection) -> bool:
    return not (await conn.execute(text("SELECT EXISTS (SELECT 1 FROM chunks)"))).scalar()


async def embed_texts(texts: list[Text], embedder: Embeddings) -> list[list[float]]:
    return await asyncio.to_thread(embedder.embed_documents, [t.content for t in texts])


async def insert_texts(
    conn: AsyncConnection, texts: list[Text], vectors: list[list[float]]
) -> None:
    await conn.execute(
        text(
            "INSERT INTO chunks (text_id, source, content, embedding) "
            "VALUES (:text_id, :source, :content, CAST(:vector AS vector))"
        ),
        [
            {
                "text_id": t.text_id,
                "source": t.source,
                "content": t.content,
                "vector": to_vector(v),
            }
            for t, v in zip(texts, vectors, strict=True)
        ],
    )
    # In our runs, an index rebuilt after loading usually missed fewer texts.
    await conn.execute(text("REINDEX INDEX chunks_embedding_hnsw"))


async def replace_texts(
    engine: AsyncEngine, texts: list[Text], embedder: Embeddings, schema: str | None = None
) -> None:
    """One transaction: if anything fails, the old texts stay."""
    # Embed first: TRUNCATE locks the table, and searches wait until the transaction ends.
    vectors = await embed_texts(texts, embedder)
    async with engine.begin() as conn:
        await create_table(conn, schema)
        await conn.execute(text("TRUNCATE chunks RESTART IDENTITY"))
        await insert_texts(conn, texts, vectors)
