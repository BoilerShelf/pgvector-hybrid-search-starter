# pgvector Hybrid Search Starter: Vector and Full-Text Search in PostgreSQL

[![CI](https://github.com/BoilerShelf/pgvector-hybrid-search-starter/actions/workflows/ci.yml/badge.svg)](https://github.com/BoilerShelf/pgvector-hybrid-search-starter/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Hybrid search in PostgreSQL with pgvector: search by meaning and by exact words in one SQL query. See where vectors alone go wrong, and what combining both rankings changes, for better and for worse. It is a small backend for developers who want to measure hybrid search before adding it to their own RAG app.

It needs no API key. The first start downloads a local embedding model (the download measured 67 MB).

Need the full application? See [RAG starter kits](https://www.boilershelf.com/store/rag-starter-kits?utm_source=github&utm_medium=readme&utm_campaign=pgvector-hybrid-search-starter).

## Example: vector, keyword and hybrid results

A real run on the sample texts. `GET /api/v1/compare?query=E-4120` shows the top 3 of each search. Shown here as ids and text:

| | Vectors only | Words only | Combined |
|---|---|---|---|
| 1 | `errors#8` Error E-4121: the cable is loose. (wrong) | `errors#4` Error E-4120: the clock is not set. | `errors#4` Error E-4120: the clock is not set. |
| 2 | `errors#4` Error E-4120: the clock is not set. | `guides#3` After you replace the battery... | `guides#3` After you replace the battery... |
| 3 | `guides#6` A dusty lens or a sticker... | `errors#1` Error E-4012: the base station... | `errors#8` Error E-4121: the cable is loose. |

One result of `POST /api/v1/search` for `What does E-4120 mean?`:

```json
{
  "id": 37,
  "text_id": "errors#4",
  "source": "errors.txt",
  "content": "Error E-4120: the clock is not set.",
  "score": 0.03252247488101533,
  "vector_rank": 2,
  "keyword_rank": 1,
  "vector_distance": 0.3196254182085133
}
```

## Features

- One table with a `vector` column (HNSW index) and a generated `tsvector` column (GIN index).
- One SQL query that ranks by meaning and by words, then combines the two rankings.
- That query as a LangChain retriever, behind FastAPI.
- A way to measure each search on its own, on the samples or on your texts.

**Stack:** Python 3.12, FastAPI, PostgreSQL, pgvector, SQLAlchemy 2 (async), LangChain, fastembed, Docker Compose, pytest.

## Quick start: run pgvector hybrid search locally

Needs Docker. No key and no `.env` file.

```bash
git clone https://github.com/BoilerShelf/pgvector-hybrid-search-starter.git
cd pgvector-hybrid-search-starter
docker compose up
```

Then, in another terminal:

```bash
curl "http://localhost:8000/api/v1/compare?query=E-4120"
```

The interactive docs are at http://localhost:8000/docs.

The kit searches short texts that you load as JSON. It returns texts, not answers.

## API: search and compare

| Route | Use |
|---|---|
| `POST /api/v1/search` | Body `{"query": "...", "limit": 5}`. Query 1 to 500 characters, not blank; limit 1 to 20 |
| `GET /api/v1/compare?query=...` | The top 3 by vectors, by words and combined |
| `GET /health` | `{"status": "ok", "database": "ok"}`, or 503 |

| Field of a result | Meaning |
|---|---|
| `text_id` | A readable id such as `returns#2` (or your own). The same after a reload of the same file |
| `score` | The combined rank score. It orders results; it does not say how good a match is |
| `vector_rank`, `keyword_rank` | The place in each search, or null when that search did not find the text |
| `vector_distance` | Cosine distance. Lower is closer in meaning |

Errors have one shape: `{"error": {"code": "...", "message": "...", "details": {}}}`. The codes are `VALIDATION_ERROR` (422) and `DATABASE_UNAVAILABLE` (503).

## How it works: reciprocal rank fusion in SQL

```mermaid
flowchart LR
    Q[Question] --> E[Local embedding model]
    E --> V[20 closest by vector]
    Q --> K[20 best by words]
    V --> F["Add 1 / (60 + rank) from each list"]
    K --> F
    F --> R[Ranked texts]
```

The query is in [`backend/app/services/search.py`](backend/app/services/search.py), the table in [`backend/app/schema.sql`](backend/app/schema.sql). Adding up `1 / (60 + rank)` is called reciprocal rank fusion. It uses the places in each list, because the two kinds of score cannot be compared.

### Any word, not every word

The [guide's](https://www.boilershelf.com/articles/hybrid-search-postgresql-pgvector-full-text?utm_source=github&utm_medium=readme&utm_campaign=pgvector-hybrid-search-starter) query uses `websearch_to_tsquery`, which needs **every** word of the question to be in the text. "What does E-4012 mean?" then finds nothing by words, because no text contains "mean". This kit matches **any** word:

```sql
replace(plainto_tsquery('english', :query)::text, ' & ', ' | ')::tsquery
```

`plainto_tsquery` cleans the input first, and the question is always a bound parameter.

The guide also filters by project and can cut off distant matches. This kit does neither.

### The retriever

Run this from `backend/`, with the database up and texts loaded:

```python
import asyncio

from app.core.config import get_settings
from app.services.database import make_engine
from app.services.embeddings import BgeEmbedder
from app.services.retriever import HybridRetriever


async def main() -> None:
    engine = make_engine(get_settings().database_url)
    retriever = HybridRetriever(engine=engine, embedder=BgeEmbedder(), limit=3)
    for document in await retriever.ainvoke("What does E-4012 mean?"):
        print(document.id, document.page_content)
    await engine.dispose()


asyncio.run(main())
```

`.invoke()` works too, in a script that is not already async. Each `Document` has the `text_id` as its `id`, and `source`, `score`, the ranks and the distance in its metadata.

## What we measured

`python -m app.measure` runs 110 questions on 53 sample texts. Each search is counted on its own results. "Guide" is the combined query with every word required.

First result right:

| Questions | Count | Vectors | Words | Guide | This kit |
|---|---|---|---|---|---|
| Bare codes | 32 | 31 | 32 | 32 | 32 |
| Questions with a code | 40 | 35 | 39 | 35 | 40 |
| Plain questions | 16 | 14 | 7 | 14 | 11 |
| Longer texts | 12 | 8 | 9 | 8 | 6 |
| Codes typed differently | 10 | 6 | 1 | 6 | 6 |
| **All** | 110 | 94 | 88 | 95 | 95 |

Right text in the first 5 (`--top 5`):

| | Vectors | Words | Guide | This kit |
|---|---|---|---|---|
| All 110 | 108 | 97 | 108 | 107 |

Read this honestly:

- The texts and questions are ours, there are few of them, and most contain a code.
- Combined search helps with questions that hold a code (40 against 35 for vectors).
- It **loses** on plain and longer questions, where common words pull in the wrong text first.
- Over all 110 it is no better than the guide's query.

Measure on your own data:

```bash
docker compose exec backend uv run --no-dev python -m app.measure
```

With `--texts` and `--questions` it takes your files. A question looks like `{"group": "...", "question": "...", "expected_text": "..."}`: a result is right when it contains `expected_text`.

### With more texts

We also added 2,413 unrelated natural texts (documentation strings from Python's standard library) and ran the same questions once. First result right: vectors 92, words 52, guide 93, this kit 97. Codes stayed at 32 of 32.

### The vector index is approximate

The HNSW index can miss texts that a full scan would find. In that run with 2,466 texts, vectors got 82 of 110 with PostgreSQL's defaults, and 92, the same as a full scan, after an index rebuild and a higher `hnsw.ef_search`. The kit rebuilds the index after loading and sets `ef_search` to 200. These index numbers are from single runs: an HNSW index differs a little from one build to the next, and the results with it.

This does not remove the problem. With 5,000 added texts that were almost all alike, the index put the right text first for 5 of 110 questions, where a full scan did for 90. A rebuild and `ef_search` at 400 only reached 30. If your texts repeat a lot (tickets, logs, product variants), compare the index with a full scan before you trust it.

On the 53 samples PostgreSQL reads the whole table and does not use the index. We make no speed claim.

## Your own texts

The file is a JSON list. `id` is optional. A text can have up to 1,500 characters, because the model ignores what is past its limit.

```json
[{"source": "faq.txt", "content": "The office cat is called Biscuit."}]
```

```bash
docker compose cp my_texts.json backend:/app/my_texts.json
docker compose exec backend uv run --no-dev python -m app.load my_texts.json
```

This **replaces** all texts. If the file is not valid, nothing changes. The samples are loaded at start only when the table is empty.

## Things to know

- Codes match by words only as written: `E-4021` is found, `E4021` is not.
- There is no cut-off. "Who won the football match?" still returns the nearest texts.
- English only.
- A question of words like "the" gives no word results. The vector results remain.

## Configuration

| Variable | Default | Use |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://postgres:postgres@localhost:5435/search` | Where PostgreSQL is. Set in `backend/.env`. Compose sets its own |

The database user needs the right to run `CREATE EXTENSION vector`, or the extension must exist already.

## Run without Docker

On an Intel Mac use the Docker quick start instead: `onnxruntime`, which the embedder needs, has no current build for it.

Needs Python 3.12 or newer and a PostgreSQL with [pgvector](https://github.com/pgvector/pgvector). Set `DATABASE_URL` if yours differs from the default.

```bash
cd backend
uv sync
uv run uvicorn main:app
```

With plain `pip`:

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e .
uvicorn main:app
```

## Tests and linting

The tests need a real PostgreSQL with pgvector, and use a fake embedder, so no model is downloaded. They work in their own schema. With the Compose database (`docker compose up db`) no setting is needed; for another one set `TEST_DATABASE_URL`.

```bash
cd backend
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

**What has been checked.** On Linux, without Docker: PostgreSQL 18.7 with pgvector 0.8.1, the real embedding model, 39 tests, the API and both commands. With `docker compose up`, also on Linux: pgvector 0.8.6, the same search results and the same counts on the 110 questions, and loading a text file. macOS and Windows were not tried.

## Project layout

```text
backend/
  app/schema.sql   the table and its two indexes
  app/services/    search.py (the query), retriever.py, database.py, store.py, texts.py, embeddings.py
  app/routers/     app/schemas/    app/core/
  app/load.py      load your texts
  app/measure.py   compare the searches
  samples/         texts.json, questions.json
  tests/
docker-compose.yml
```

## What is not included

Uploading or splitting your own documents, answers written by a model, separate projects or users, a cut-off for bad matches, reranking, languages other than English, a chat, a screen, accounts.

## Taking it further

To use this for real you would add: loading and splitting your own documents, a separate exact field for codes and part numbers, a rule for "nothing fits", and a question set from your own users to measure with.

## Free kit or full kit

| | This free kit | [RAG starter kits](https://www.boilershelf.com/store/rag-starter-kits?utm_source=github&utm_medium=readme&utm_campaign=pgvector-hybrid-search-starter) |
|---|---|---|
| What it is | A small backend that shows one search query | Complete applications for retrieval-augmented generation, delivered as source code you host |
| Your documents | Short texts you load as JSON | Document ingestion |
| Interface | API only | A chat interface that answers from your own documents |

The full kit column comes from the category page. Each kit differs.

## FAQ

**Does it need an API key?**
No. The embedding model runs locally and no text model is called. The first start downloads the embedding model.

**Is hybrid search always better than vector search?**
No. In our small test it helped with questions that hold a code and lost on plain and longer questions. Measure it on your own texts with `python -m app.measure`.

**Can I search my own documents?**
Yes, as short texts in a JSON file, up to 1,500 characters each. It does not upload or split documents.

**Can I use it in a commercial project?**
Yes. It is MIT licensed. Add authentication first: the API has no login.

## Learn more

- Guide: [Hybrid Search in PostgreSQL With pgvector and Full-Text Search](https://www.boilershelf.com/articles/hybrid-search-postgresql-pgvector-full-text?utm_source=github&utm_medium=readme&utm_campaign=pgvector-hybrid-search-starter)
- Full applications: [RAG starter kits](https://www.boilershelf.com/store/rag-starter-kits?utm_source=github&utm_medium=readme&utm_campaign=pgvector-hybrid-search-starter) are paid source code for complete RAG applications.
- All kits: [boilershelf.com](https://www.boilershelf.com/?utm_source=github&utm_medium=readme&utm_campaign=pgvector-hybrid-search-starter)

## Contributing

Bug reports and small fixes are welcome. Please open an issue before a large change.

## License

MIT. See [LICENSE](LICENSE).
