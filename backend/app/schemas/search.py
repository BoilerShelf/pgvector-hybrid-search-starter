from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field


def _clean(value: str) -> str:
    # PostgreSQL text cannot hold these, so say 422 and not "database unavailable".
    if "\x00" in value or any("\ud800" <= char <= "\udfff" for char in value):
        raise ValueError("The query holds a character that cannot be searched.")
    if not value.strip():
        raise ValueError("The query must not be blank.")
    return value


Query = Annotated[str, Field(min_length=1, max_length=500), AfterValidator(_clean)]


class SearchRequest(BaseModel):
    query: Query
    limit: int = Field(default=5, ge=1, le=20)


class Result(BaseModel):
    id: int
    text_id: str
    source: str
    content: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    vector_distance: float


class SearchResponse(BaseModel):
    results: list[Result]


class CompareResponse(BaseModel):
    query: str
    vector: list[Result]
    keyword: list[Result]
    combined: list[Result]
