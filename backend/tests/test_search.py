import asyncio
import threading

from langchain_core.runnables import RunnableLambda
from sqlalchemy import text

from app.services.database import make_engine, replace_texts
from app.services.retriever import HybridRetriever
from app.services.search import search, top_by_vector, top_by_words
from app.services.texts import SAMPLES, Text, read_texts
from tests.conftest import SCHEMA, URL
from tests.fakes import FakeEmbedder, vector

# By meaning, seen from the query: near, then both, then far. By words: only "both" and "word".
FIXED = {
    "zebra": vector(1.0),
    "near in meaning": vector(1.0, 0.1),
    "zebra both ways": vector(1.0, 0.2),
    "zebra zebra word only": vector(0.0, 1.0),
}
FILLERS = {f"other {n}": vector(1.0, 0.3 + n / 100) for n in range(20)}


async def _load(embedder: FakeEmbedder, contents: list[str]):
    engine = make_engine(URL, SCHEMA)
    texts = [Text(f"t#{n}", "t.txt", content) for n, content in enumerate(contents, start=1)]
    await replace_texts(engine, texts, embedder, SCHEMA)
    return engine


async def test_scores_and_missing_ranks(clean_schema):
    embedder = FakeEmbedder(FIXED | FILLERS)
    contents = ["near in meaning", "zebra both ways", "zebra zebra word only", *FILLERS]
    engine = await _load(embedder, contents)

    hits = {h.content: h for h in await search(engine, embedder, "zebra")}
    await engine.dispose()

    both = hits["zebra both ways"]
    assert both.score == 1 / 62 + 1 / 62  # second in both lists
    assert max(hits.values(), key=lambda h: h.score) is both
    near = hits["near in meaning"]
    assert (near.vector_rank, near.keyword_rank, near.score) == (1, None, 1 / 61)
    # It is 23rd by meaning, so only the words found it, and it is still kept.
    word = hits["zebra zebra word only"]
    assert (word.vector_rank, word.keyword_rank, word.score) == (None, 1, 1 / 61)
    assert top_by_vector(list(hits.values()), 1) == [near]
    assert top_by_words(list(hits.values()), 1) == [word]


async def test_any_word_finds_a_code(clean_schema):
    embedder = FakeEmbedder()
    engine = make_engine(URL, SCHEMA)
    await replace_texts(engine, read_texts(SAMPLES / "texts.json"), embedder, SCHEMA)
    query = "What does E-4012 mean?"

    best = top_by_words(await search(engine, embedder, query), 2)
    strict = await search(engine, embedder, query, words="all")
    await engine.dispose()

    assert any("E-4012" in hit.content for hit in best)
    assert all(hit.keyword_rank is None for hit in strict)  # why the kit matches any word


async def test_equal_scores_keep_one_order(clean_schema):
    embedder = FakeEmbedder({"same": vector(1.0), "q": vector(1.0)})
    engine = await _load(embedder, ["same"] * 5)

    runs = [[h.id for h in await search(engine, embedder, "q")] for _ in range(3)]
    await engine.dispose()

    assert runs == [[1, 2, 3, 4, 5]] * 3


async def test_reload_restarts_the_ids(clean_schema):
    embedder = FakeEmbedder()
    engine = await _load(embedder, ["first", "second"])
    await engine.dispose()
    engine = await _load(embedder, ["third"])

    async with engine.connect() as conn:
        rows = (await conn.execute(text("SELECT id, content FROM chunks"))).all()
    await engine.dispose()

    assert rows == [(1, "third")]


async def test_search_works_while_texts_are_embedded(clean_schema):
    class Slow(FakeEmbedder):
        def embed_documents(self, texts):
            started.set()
            release.wait(timeout=10)
            return super().embed_documents(texts)

    started, release = threading.Event(), threading.Event()
    engine = await _load(FakeEmbedder(), ["old text"])
    texts = [Text("t#1", "t.txt", "new text")]
    loading = asyncio.create_task(replace_texts(engine, texts, Slow(), SCHEMA))
    await asyncio.to_thread(started.wait, 10)

    hits = await asyncio.wait_for(search(engine, FakeEmbedder(), "text"), timeout=3)
    release.set()
    await loading
    await engine.dispose()

    assert [h.content for h in hits] == ["old text"]


async def test_retriever_in_a_chain(clean_schema):
    embedder = FakeEmbedder()
    engine = await _load(embedder, ["red apples", "green pears"])
    retriever = HybridRetriever(engine=engine, embedder=embedder, limit=1, schema_name=SCHEMA)
    chain = retriever | RunnableLambda(lambda docs: [(d.id, d.page_content) for d in docs])

    assert await chain.ainvoke("pears") == [("t#2", "green pears")]
    await engine.dispose()


async def test_retriever_without_async(clean_schema):
    embedder = FakeEmbedder()
    engine = await _load(embedder, ["red apples", "green pears"])
    await engine.dispose()
    retriever = HybridRetriever(engine=engine, embedder=embedder, schema_name=SCHEMA)

    # .invoke() runs its own event loop, so call it from a thread here.
    documents = await RunnableLambda(retriever.invoke).ainvoke("apples")

    assert documents[0].id == "t#1"
    assert documents[0].metadata["source"] == "t.txt"
