from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text

from app.core.config import Settings
from app.services import store as store_module
from main import create_app
from tests.conftest import SCHEMA, URL
from tests.fakes import FakeEmbedder


async def _client(url: str) -> AsyncIterator[AsyncClient]:
    app = create_app(Settings(database_url=url), FakeEmbedder(), SCHEMA)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            client.app = app
            yield client


@pytest.fixture
async def client(clean_schema) -> AsyncIterator[AsyncClient]:
    async for c in _client(URL):
        yield c


@pytest.fixture
async def no_database() -> AsyncIterator[AsyncClient]:
    async for c in _client("postgresql+asyncpg://postgres:secret@127.0.0.1:1/search"):
        yield c


async def _count(client: AsyncClient) -> int:
    async with client.app.state.store.engine.connect() as conn:
        return (await conn.execute(text("SELECT count(*) FROM chunks"))).scalar()


async def test_search(client):
    response = await client.post("/api/v1/search", json={"query": "E-4120", "limit": 5})

    results = response.json()["results"]
    assert response.status_code == 200
    assert len(results) == 5
    assert any("E-4120" in r["content"] and r["keyword_rank"] for r in results)
    assert results[0]["vector_distance"] >= 0


async def test_compare(client):
    body = (await client.get("/api/v1/compare", params={"query": "E-4120"})).json()

    assert [len(body[name]) for name in ("vector", "keyword", "combined")] == [3, 3, 3]


@pytest.mark.parametrize(
    "query",
    ["the", 'a "quoted', "a & b | (c", "!:*", "'; DROP TABLE chunks; --", "naïve 東京 🙂"],
)
async def test_odd_queries(client, query):
    before = await _count(client)

    response = await client.post("/api/v1/search", json={"query": query})

    assert response.status_code == 200
    assert await _count(client) == before


@pytest.mark.parametrize(
    "body",
    [
        b'{"query": ""}',
        b'{"query": "   "}',
        b'{"query": "a\\u0000b"}',
        b'{"query": "\\ud800"}',
        b'{"query": "a", "limit": 0}',
        b'{"query": "a", "limit": 21}',
        b'{"query": "' + b"a" * 501 + b'"}',
        b"not json",
        b"{}",
    ],
)
async def test_bad_requests(client, body):
    headers = {"content-type": "application/json"}

    response = await client.post("/api/v1/search", content=body, headers=headers)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_blank_compare(client):
    response = await client.get("/api/v1/compare", params={"query": "  "})

    assert response.status_code == 422


async def test_samples_load_once(client):
    before = await _count(client)
    async for second in _client(URL):
        assert await _count(second) == before


async def test_recovers_after_an_error(client, monkeypatch):
    async def lost(*args):
        raise ConnectionResetError

    with monkeypatch.context() as patched:
        patched.setattr(store_module, "search", lost)
        first = await client.post("/api/v1/search", json={"query": "refund"})
    second = await client.post("/api/v1/search", json={"query": "refund"})

    assert first.status_code == 503
    assert second.status_code == 200


async def test_database_down(no_database, caplog):
    search = await no_database.post("/api/v1/search", json={"query": "secret words"})
    health = await no_database.get("/health")

    assert search.status_code == 503
    assert search.json()["error"]["code"] == "DATABASE_UNAVAILABLE"
    assert health.status_code == 503
    assert health.json()["database"] == "unreachable"
    assert "secret" not in caplog.text


async def test_health(client):
    assert (await client.get("/health")).json() == {"status": "ok", "database": "ok"}
