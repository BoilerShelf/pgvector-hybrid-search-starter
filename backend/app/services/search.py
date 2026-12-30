"""The one query: the best texts by meaning, the best by words, then both rankings added up."""

import asyncio
from dataclasses import dataclass
from typing import Literal

from langchain_core.embeddings import Embeddings
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.services.database import to_vector

CANDIDATES = 20  # how many texts each search may put forward
RRF_K = 60
# The HNSW index is approximate. It keeps this many possible matches while it searches
# (PostgreSQL's default is 40): higher misses fewer texts and takes longer.
EF_SEARCH = 200

# plainto_tsquery cleans the input and joins the words with "&" (all of them must match).
# Turning that into "|" means any word may match.
ANY_WORD = "replace(plainto_tsquery('english', :query)::text, ' & ', ' | ')::tsquery"
# The stricter form, used only to compare in app/measure.py.
ALL_WORDS = "websearch_to_tsquery('english', :query)"

SQL = f"""
WITH vector_candidates AS MATERIALIZED (
    SELECT id, embedding <=> CAST(:vector AS vector) AS distance
    FROM chunks ORDER BY distance LIMIT {CANDIDATES}
),
by_vector AS (
    SELECT id, row_number() OVER (ORDER BY distance, id) AS rank FROM vector_candidates
),
keyword_candidates AS (
    SELECT c.id, ts_rank_cd(c.tsv, q.words) AS relevance
    FROM chunks c, (SELECT {{words}} AS words) q
    WHERE c.tsv @@ q.words
    ORDER BY relevance DESC, c.id LIMIT {CANDIDATES}
),
by_keyword AS (
    SELECT id, row_number() OVER (ORDER BY relevance DESC, id) AS rank FROM keyword_candidates
),
fused AS (
    SELECT id, sum(1.0 / ({RRF_K} + rank)) AS score
    FROM (SELECT * FROM by_vector UNION ALL SELECT * FROM by_keyword) both_lists
    GROUP BY id
)
SELECT c.id, c.text_id, c.source, c.content, f.score,
       v.rank AS vector_rank, k.rank AS keyword_rank,
       c.embedding <=> CAST(:vector AS vector) AS vector_distance
FROM fused f
JOIN chunks c ON c.id = f.id
LEFT JOIN by_vector v ON v.id = f.id
LEFT JOIN by_keyword k ON k.id = f.id
ORDER BY f.score DESC, c.id
"""

# Every text either search put forward, so callers can also see each search on its own.
EVERYTHING = 2 * CANDIDATES


@dataclass(frozen=True)
class Hit:
    id: int
    text_id: str
    source: str
    content: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    vector_distance: float


async def search(
    engine: AsyncEngine,
    embedder: Embeddings,
    query: str,
    words: Literal["any", "all"] = "any",
) -> list[Hit]:
    """Best first. Cut the list to the number of results you want."""
    vector = await asyncio.to_thread(embedder.embed_query, query)
    statement = text(SQL.format(words=ANY_WORD if words == "any" else ALL_WORDS))
    async with engine.begin() as conn:
        await conn.execute(text(f"SET LOCAL hnsw.ef_search = {EF_SEARCH}"))
        rows = await conn.execute(statement, {"vector": to_vector(vector), "query": query})
        return [Hit(**{**row, "score": float(row["score"])}) for row in rows.mappings()]


def top_by_vector(hits: list[Hit], limit: int) -> list[Hit]:
    found = [h for h in hits if h.vector_rank is not None]
    return sorted(found, key=lambda h: h.vector_rank)[:limit]


def top_by_words(hits: list[Hit], limit: int) -> list[Hit]:
    found = [h for h in hits if h.keyword_rank is not None]
    return sorted(found, key=lambda h: h.keyword_rank)[:limit]
