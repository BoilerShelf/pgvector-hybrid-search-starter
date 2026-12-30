"""The search as a LangChain retriever, so it fits into any chain."""

import asyncio

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.pool import NullPool

from app.services.database import make_engine
from app.services.search import Hit, search


def to_document(hit: Hit) -> Document:
    return Document(
        id=hit.text_id,
        page_content=hit.content,
        metadata={
            "source": hit.source,
            "score": hit.score,
            "vector_rank": hit.vector_rank,
            "keyword_rank": hit.keyword_rank,
            "vector_distance": hit.vector_distance,
        },
    )


class HybridRetriever(BaseRetriever):
    engine: AsyncEngine
    embedder: Embeddings
    limit: int = 5
    schema_name: str | None = None  # only the tests set this

    model_config = {"arbitrary_types_allowed": True}

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        hits = await search(self.engine, self.embedder, query)
        return [to_document(hit) for hit in hits[: self.limit]]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        """For `.invoke()` in a script. Inside async code, use `.ainvoke()`."""
        return asyncio.run(self._search_once(query))

    async def _search_once(self, query: str) -> list[Document]:
        # A pooled connection belongs to one event loop, so this call opens its own.
        url = self.engine.url.render_as_string(hide_password=False)
        engine = make_engine(url, self.schema_name, poolclass=NullPool)
        try:
            hits = await search(engine, self.embedder, query)
        finally:
            await engine.dispose()
        return [to_document(hit) for hit in hits[: self.limit]]
