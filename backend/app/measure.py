"""Run each search on a list of questions: `python -m app.measure`.

It loads the texts into a separate schema and removes it afterwards, so the texts you
loaded are not touched.
"""

import argparse
import asyncio
import json
from pathlib import Path

from langchain_core.embeddings import Embeddings
from sqlalchemy import text

from app.core.config import get_settings
from app.services.database import make_engine, replace_texts
from app.services.embeddings import build_embedder
from app.services.search import EVERYTHING, Hit, search, top_by_vector, top_by_words
from app.services.texts import SAMPLES, read_texts

SCHEMA = "measure_run"
COLUMNS = ("Vectors", "Words", "Guide", "This kit")
Counts = dict[str, list[int]]  # group -> [questions, right per column...]


def _found(hits: list[Hit], expected: str) -> bool:
    return any(expected in hit.content for hit in hits)


async def measure(
    url: str, embedder: Embeddings, texts: Path, questions: Path, top: int = 1
) -> Counts:
    cases = json.loads(questions.read_text(encoding="utf-8"))
    loaded = read_texts(texts)
    engine = make_engine(url, SCHEMA)
    counts: Counts = {}
    try:
        await replace_texts(engine, loaded, embedder, SCHEMA)
        async with engine.begin() as conn:
            await conn.execute(text("ANALYZE chunks"))  # so the planner knows the table size
        for case in cases:
            query, expected = case["question"], case["expected_text"]
            hits = await search(engine, embedder, query)
            guide = await search(engine, embedder, query, words="all")
            right = [
                _found(top_by_vector(hits, top), expected),
                _found(top_by_words(hits, top), expected),
                _found(guide[:top], expected),
                _found(hits[:top], expected),
            ]
            row = counts.setdefault(case["group"], [0] * (len(COLUMNS) + 1))
            row[0] += 1
            for column, ok in enumerate(right, start=1):
                row[column] += ok
    finally:
        async with engine.begin() as conn:
            await conn.execute(text(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE"))
        await engine.dispose()
    return counts


def table(counts: Counts, top: int) -> str:
    where = "first result" if top == 1 else f"in the first {top}"
    lines = [
        f"Questions answered right ({where}).",
        "Guide: the query from the article, where every word must match.",
        "",
    ]
    header = f"{'Group':<26}{'Count':>6}" + "".join(f"{name:>11}" for name in COLUMNS)
    total = [sum(column) for column in zip(*counts.values(), strict=True)]
    for name, row in [("", None), *counts.items(), ("All", total)]:
        if row is None:
            lines.append(header)
        else:
            lines.append(f"{name:<26}{row[0]:>6}" + "".join(f"{n:>11}" for n in row[1:]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texts", type=Path, default=SAMPLES / "texts.json")
    parser.add_argument("--questions", type=Path, default=SAMPLES / "questions.json")
    parser.add_argument("--top", type=int, default=1, choices=range(1, EVERYTHING + 1))
    args = parser.parse_args()
    url = get_settings().database_url
    counts = asyncio.run(measure(url, build_embedder(), args.texts, args.questions, args.top))
    print(table(counts, args.top))


if __name__ == "__main__":
    main()
