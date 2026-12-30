"""The tests need a real PostgreSQL with pgvector. They work in their own schema, so texts
you loaded are not touched."""

import os
from collections.abc import AsyncIterator

import pytest
from sqlalchemy import text

from app.services.database import make_engine

URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://postgres:postgres@localhost:5435/search"
)
SCHEMA = "kit_test"


async def _drop_schema() -> None:
    engine = make_engine(URL)
    async with engine.begin() as conn:
        await conn.execute(text(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE"))
    await engine.dispose()


@pytest.fixture
async def clean_schema() -> AsyncIterator[None]:
    await _drop_schema()
    yield
    await _drop_schema()
