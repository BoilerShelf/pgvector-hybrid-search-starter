"""Replace the texts with your own: `python -m app.load my_texts.json`."""

import argparse
import asyncio
import sys
from pathlib import Path

from app.core.config import get_settings
from app.services.database import make_engine, replace_texts
from app.services.embeddings import build_embedder
from app.services.store import DATABASE_ERRORS
from app.services.texts import read_texts


async def load(path: Path) -> int:
    texts = read_texts(path)  # checked before anything in the database changes
    engine = make_engine(get_settings().database_url)
    try:
        await replace_texts(engine, texts, build_embedder())
    finally:
        await engine.dispose()
    return len(texts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help='JSON list of {"source", "content", "id"?}')
    path = parser.parse_args().file
    try:
        count = asyncio.run(load(path))
    except (OSError, ValueError) as exc:
        if isinstance(exc, ConnectionError | TimeoutError):
            sys.exit("The database is not available. Check DATABASE_URL.")
        sys.exit(f"Not loaded: {exc}")
    except DATABASE_ERRORS as exc:
        sys.exit(f"Not loaded, database error: {type(exc).__name__}")
    print(f"Loaded {count} texts. They replace the earlier ones.")


if __name__ == "__main__":
    main()
