from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Query, Request

from app.schemas import search as schemas
from app.services.search import Hit, top_by_vector, top_by_words

router = APIRouter()


def _results(hits: list[Hit]) -> list[schemas.Result]:
    return [schemas.Result(**asdict(hit)) for hit in hits]


@router.post("/search", response_model=schemas.SearchResponse)
async def search(body: schemas.SearchRequest, request: Request) -> schemas.SearchResponse:
    hits = await request.app.state.store.search(body.query)
    return schemas.SearchResponse(results=_results(hits[: body.limit]))


@router.get("/compare", response_model=schemas.CompareResponse)
async def compare(
    request: Request, query: Annotated[schemas.Query, Query()]
) -> schemas.CompareResponse:
    hits = await request.app.state.store.search(query)
    return schemas.CompareResponse(
        query=query,
        vector=_results(top_by_vector(hits, 3)),
        keyword=_results(top_by_words(hits, 3)),
        combined=_results(hits[:3]),
    )
